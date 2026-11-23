"""One Person 2 backbone, Person 3 reward head and Person 4 bias heads."""
from dataclasses import asdict, dataclass
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import torch
from torch import nn
from biasformer.person2 import NextChoiceModel, ROLE, SPECIAL, ROLE_INIT_WORDS
from biasformer.bias_heads import BiasHead
from biasformer.bias_schema import BIAS_NAMES
from biasformer.person3_bridge import ValueHead, masked_reward_loss, feedback_loss


@dataclass
class JointConfig:
    model_name: str = "answerdotai/ModernBERT-base"
    cognitive: bool = True
    max_length: int = 1024
    max_history: int = 5
    dropout: float = 0.1
    reward_weight: float = 1.0
    bias_weight: float = 1.0
    intensity_weight: float = 0.5
    feedback_weight: float = 0.0
    feedback_mode: str = "consistency"
    feedback_rationale: str = ""

    def __post_init__(self):
        if self.max_length < 8 or self.max_history < 1:
            raise ValueError("Positive context settings required")
        for w in (self.reward_weight, self.bias_weight, self.intensity_weight, self.feedback_weight):
            if not math.isfinite(w) or w < 0:
                raise ValueError("Loss weights must be finite and nonnegative")
        if self.feedback_mode not in {"consistency", "margin"}:
            raise ValueError("Integrated masking batches support consistency or margin objectives")
        if self.feedback_weight and not self.feedback_rationale:
            raise ValueError("Feedback training requires a documented intervention rationale")


class BiasFormer(nn.Module):
    def __init__(self, choice_model, config):
        super().__init__()
        self.choice_model, self.joint_config = choice_model, config
        hidden = choice_model.backbone.config.hidden_size
        self.reward_head = ValueHead(hidden)
        self.bias_head = BiasHead(hidden, classification_weight=config.bias_weight,
                                  intensity_weight=config.intensity_weight)
        self.register_buffer("reward_mean", torch.tensor(0.0))
        self.register_buffer("reward_scale", torch.tensor(1.0))
        self.trained_tasks = []

    def forward(self, input_ids, attention_mask):
        logits, pooled, _ = self.choice_model(input_ids, attention_mask, return_pooled=True)
        return dict(choice_logits=logits, reward=self.reward_head.selected(pooled),
                    bias=self.bias_head(pooled), pooled=pooled)

    def from_pooled(self, pooled):
        """Same heads on cached representations from a frozen shared encoder."""
        return dict(choice_logits=self.choice_model.head(pooled),
                    reward=self.reward_head.selected(pooled), bias=self.bias_head(pooled), pooled=pooled)

    def objective(self, outputs, batch, modified_logits=None, pair_mask=None):
        cm = batch["choice_mask"]
        losses = {"choice": nn.functional.cross_entropy(outputs["choice_logits"][cm], batch["choices"][cm])
                  if cm.any() else outputs["choice_logits"].new_zeros(())}
        if self.joint_config.reward_weight and batch["reward_mask"].any():
            reward = (batch["rewards"] - self.reward_mean) / self.reward_scale
            losses["reward"] = masked_reward_loss(outputs["reward"], reward, batch["reward_mask"])
        else:
            # No gradient tensor: AdamW must not decay a head with no reward objective.
            losses["reward"] = outputs["reward"].new_zeros(())
        c = self.joint_config
        # Reuse Person 4 losses individually so disabled/all-missing branches
        # have no gradient tensor (and cannot move through AdamW decay).
        losses["bias"] = (self.bias_head.loss_fn.cls_loss_fn(outputs["bias"].cls_logits,
            batch["cls_targets"], batch["cls_mask"]) if c.bias_weight and batch["cls_mask"].any()
            else outputs["bias"].cls_logits.new_zeros(()))
        losses["intensity"] = (self.bias_head.loss_fn.int_loss_fn(outputs["bias"].int_logits,
            batch["int_targets"], batch["int_mask"]) if c.intensity_weight and batch["int_mask"].any()
            else outputs["bias"].int_logits.new_zeros(()))
        total = (losses["choice"] + c.reward_weight * losses["reward"]
                 + c.bias_weight * losses["bias"] + c.intensity_weight * losses["intensity"])
        if c.feedback_weight:
            if modified_logits is None or pair_mask is None:
                raise ValueError("Feedback enabled but no aligned intervention batch supplied")
            losses["feedback"] = feedback_loss(outputs["choice_logits"].softmax(-1),
                modified_logits.softmax(-1), pair_mask, mode=c.feedback_mode, rationale=c.feedback_rationale)
            total = total + c.feedback_weight * losses["feedback"]
        return total, losses


def build_model(config, head_seed=None):
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.padding_side = "right"
    backbone = AutoModel.from_pretrained(config.model_name, attn_implementation="sdpa")
    if config.cognitive:
        word_ids = {token: tokenizer(word, add_special_tokens=False)["input_ids"]
                    for token, word in ROLE_INIT_WORDS.items()}
        tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL})
        backbone.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)
        with torch.no_grad():
            embeddings = backbone.get_input_embeddings().weight
            for token, ids in word_ids.items():
                embeddings[tokenizer.convert_tokens_to_ids(token)].copy_(embeddings[ids].mean(0))
    # Optional isolated head seed prevents role-token resizing from changing the
    # initial common heads. Legacy callers retain their existing RNG behavior.
    with torch.random.fork_rng(devices=[]) if head_seed is not None else nullcontext():
        if head_seed is not None:
            torch.default_generator.manual_seed(head_seed)
        choice = NextChoiceModel(backbone,
            cur_id=tokenizer.convert_tokens_to_ids(ROLE["CUR"]) if config.cognitive else None,
            dropout=config.dropout, sep_id=tokenizer.sep_token_id)
        model = BiasFormer(choice, config)
    return tokenizer, model


def import_person2(model, tokenizer, checkpoint_path):
    """Strict import: no silently discarded weights or incompatible token IDs."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if bool(checkpoint["cog"]) != model.joint_config.cognitive:
        raise ValueError("Person 2 checkpoint uses a different role-token variant")
    from transformers import AutoTokenizer
    source_tokenizer = AutoTokenizer.from_pretrained(Path(checkpoint_path).parent, local_files_only=True)
    if source_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Person 2 tokenizer vocabulary differs")
    cfg = checkpoint.get("cfg", {})
    if "model_name" in cfg and cfg["model_name"] != model.joint_config.model_name:
        raise ValueError("Person 2 checkpoint backbone differs from configured backbone")
    for key, value in (("max_hist", model.joint_config.max_history), ("max_len", model.joint_config.max_length)):
        if key in cfg and cfg[key] != value:
            raise ValueError(f"Person 2 checkpoint context mismatch: {key}")
    model.choice_model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.trained_tasks = ["choice"]


def variant_identity(model, tokenizer):
    """Authenticate the configured pooling and tokenizer, including legacy saves."""
    cognitive = model.joint_config.cognitive
    registered = set(tokenizer.additional_special_tokens)
    role_ids = {token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL}
    if cognitive:
        if registered != set(SPECIAL) or len(set(role_ids.values())) != 6:
            raise ValueError("Model B requires exactly six registered cognitive-role tokens")
        if tokenizer.unk_token_id in role_ids.values():
            raise ValueError("Model B role token resolves to unknown")
    elif registered.intersection(SPECIAL):
        raise ValueError("Model A cannot use cognitive-role special tokens")
    choice = model.choice_model
    expected = role_ids[ROLE["CUR"]] if cognitive else None
    if choice.cur_id != expected or choice.sep_id != tokenizer.sep_token_id:
        raise ValueError("Model/tokenizer pooling identity mismatch")
    if tokenizer.padding_side != "right":
        raise ValueError("Variant pooling requires right padding")
    embeddings = choice.backbone.get_input_embeddings().weight
    if embeddings.shape[0] < len(tokenizer):
        raise ValueError("Tokenizer vocabulary exceeds checkpoint embeddings")
    vocab = json.dumps(tokenizer.get_vocab(), sort_keys=True, separators=(",", ":"))
    return dict(variant="B" if cognitive else "A", cognitive=cognitive,
                pooling="current_decision" if cognitive else "final_sep",
                tokenizer_length=len(tokenizer), tokenizer_sha256=hashlib.sha256(vocab.encode()).hexdigest(),
                role_token_ids=role_ids if cognitive else {}, sep_token_id=tokenizer.sep_token_id,
                embedding_rows=int(embeddings.shape[0]), hidden_size=int(embeddings.shape[1]))


def save_model(model, tokenizer, directory, metadata):
    identity = variant_identity(model, tokenizer)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(directory)
    model.choice_model.backbone.config.save_pretrained(directory)
    config = asdict(model.joint_config)
    bias_capabilities = {name: dict(architecturally_present=True,
        individual_supervision_supported=name in {"confirmation", "overconfidence"},
        classification_enabled=bool(model.joint_config.bias_weight),
        intensity_enabled=bool(model.joint_config.intensity_weight),
        classification_trained=f"bias:{name}" in model.trained_tasks,
        intensity_trained=f"intensity:{name}" in model.trained_tasks) for name in BIAS_NAMES}
    torch.save(dict(state_dict=model.state_dict(), config=config, bias_names=list(BIAS_NAMES),
                    trained_tasks=model.trained_tasks, metadata=metadata,
                    bias_capabilities=bias_capabilities,
                    variant_identity=identity), directory / "joint.pt")
    (directory / "integration.json").write_text(json.dumps(dict(config=config,
        trained_tasks=model.trained_tasks, metadata=metadata, variant_identity=identity,
        bias_capabilities=bias_capabilities), indent=2), encoding="utf-8")


def load_model(directory, device="cpu", expected_cognitive=None):
    from transformers import AutoTokenizer, AutoConfig, AutoModel
    directory = Path(directory)
    ck = torch.load(directory / "joint.pt", map_location="cpu", weights_only=True)
    if tuple(ck["bias_names"]) != BIAS_NAMES:
        raise ValueError("Checkpoint bias order mismatch")
    config = JointConfig(**ck["config"])
    if expected_cognitive is not None and config.cognitive != expected_cognitive:
        raise ValueError("Checkpoint model variant differs from requested variant")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    backbone = AutoModel.from_config(AutoConfig.from_pretrained(directory, local_files_only=True),
                                     attn_implementation="sdpa")
    choice = NextChoiceModel(backbone,
        cur_id=tokenizer.convert_tokens_to_ids(ROLE["CUR"]) if config.cognitive else None,
        dropout=config.dropout, sep_id=tokenizer.sep_token_id)
    model = BiasFormer(choice, config)
    model.load_state_dict(ck["state_dict"], strict=True)
    if (not torch.isfinite(model.reward_mean) or not torch.isfinite(model.reward_scale)
            or model.reward_scale.item() <= 0):
        raise ValueError("Checkpoint reward normalization must be finite with positive scale")
    identity = variant_identity(model, tokenizer)
    if "variant_identity" in ck and ck["variant_identity"] != identity:
        raise ValueError("Checkpoint tokenizer/variant identity mismatch")
    model.trained_tasks = ck["trained_tasks"]
    model.to(device).eval()
    return tokenizer, model, ck["metadata"]
