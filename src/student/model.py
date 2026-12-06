import contextlib
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class StudentModel(nn.Module):
    def __init__(self, model_name: str, max_length: int, master_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.max_length = max_length
        self.fp32_master = master_dtype == torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=master_dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.fp32_master)

    def _offload_residual(self):
        if not self.fp32_master:
            return contextlib.nullcontext()
        width = self.model.config.hidden_size

        def pack(t):
            if t.is_cuda and t.dim() == 3 and t.shape[-1] == width:
                host = torch.empty(t.size(), dtype=t.dtype, pin_memory=True)
                host.copy_(t)
                return t.device, host
            return t

        def unpack(p):
            return p[1].to(p[0], non_blocking=True) if isinstance(p, tuple) else p

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with self._amp():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return outputs.logits.to(torch.bfloat16) if self.fp32_master else outputs.logits

    def forward_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with self._amp(), self._offload_residual():
            outputs = self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = outputs.last_hidden_state
        return hidden.to(torch.bfloat16) if self.fp32_master else hidden

    @property
    def lm_head_weight(self) -> torch.Tensor:
        weight = self.model.get_output_embeddings().weight
        return weight.to(torch.bfloat16) if self.fp32_master else weight

    def save(self, path: str) -> None:
        from src.distillation.qat import apply_qat, qat_spec, remove_qat

        spec = qat_spec(self.model)
        if spec:
            remove_qat(self.model)
        if self.fp32_master:
            state = {k.removeprefix("_orig_mod."): v.to(torch.bfloat16) for k, v in self.model.state_dict().items()}
            if self.model.config.tie_word_embeddings:
                state.pop("lm_head.weight", None)
            self.model.config.torch_dtype = torch.bfloat16
            self.model.save_pretrained(path, state_dict=state)
            self.model.config.torch_dtype = torch.float32
        else:
            self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        if spec:
            apply_qat(self.model, **spec)
