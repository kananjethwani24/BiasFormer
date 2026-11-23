"""One Person 2 backbone, Person 3 reward head and Person 4 bias heads."""
from dataclasses import asdict, dataclass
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
                  if cm.any() else outputs["choice_logits"].sum() * 0}
        reward = (batch["rewards"] - self.reward_mean) / self.reward_scale
        losses["reward"] = masked_reward_loss(outputs["reward"], reward, batch["reward_mask"])
        bias = self.bias_head.compute_loss(outputs["bias"], batch)
        losses.update(bias=bias["cls_loss"], intensity=bias["int_loss"])
        c = self.joint_config
        total = losses["choice"] + c.reward_weight * losses["reward"] + bias["total_loss"]
        if c.feedback_weight:
            if modified_logits is None or pair_mask is None:
                raise ValueError("Feedback enabled but no aligned intervention batch supplied")
            losses["feedback"] = feedback_loss(outputs["choice_logits"].softmax(-1),
                modified_logits.softmax(-1), pair_mask, mode=c.feedback_mode, rationale=c.feedback_rationale)
            total = total + c.feedback_weight * losses["feedback"]
        return total, losses


def build_model(config):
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
    choice = NextChoiceModel(backbone,
        cur_id=tokenizer.convert_tokens_to_ids(ROLE["CUR"]) if config.cognitive else None,
        dropout=config.dropout, sep_id=tokenizer.sep_token_id)
    return tokenizer, BiasFormer(choice, config)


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


def save_model(model, tokenizer, directory, metadata):
    import json
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(directory)
    model.choice_model.backbone.config.save_pretrained(directory)
    config = asdict(model.joint_config)
    torch.save(dict(state_dict=model.state_dict(), config=config, bias_names=list(BIAS_NAMES),
                    trained_tasks=model.trained_tasks, metadata=metadata), directory / "joint.pt")
    (directory / "integration.json").write_text(json.dumps(dict(config=config,
        trained_tasks=model.trained_tasks, metadata=metadata), indent=2), encoding="utf-8")


def load_model(directory, device="cpu"):
    from transformers import AutoTokenizer, AutoConfig, AutoModel
    directory = Path(directory)
    ck = torch.load(directory / "joint.pt", map_location="cpu", weights_only=True)
    if tuple(ck["bias_names"]) != BIAS_NAMES:
        raise ValueError("Checkpoint bias order mismatch")
    config = JointConfig(**ck["config"])
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    backbone = AutoModel.from_config(AutoConfig.from_pretrained(directory, local_files_only=True),
                                     attn_implementation="sdpa")
    choice = NextChoiceModel(backbone,
        cur_id=tokenizer.convert_tokens_to_ids(ROLE["CUR"]) if config.cognitive else None,
        dropout=config.dropout, sep_id=tokenizer.sep_token_id)
    model = BiasFormer(choice, config)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.trained_tasks = ck["trained_tasks"]
    model.to(device).eval()
    return tokenizer, model, ck["metadata"]
