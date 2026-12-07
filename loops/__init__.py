from transformers import AutoConfig, AutoModelForCausalLM

from .config import LoopConfig, LoopedGraniteConfig
from .modeling import LoopedGraniteForCausalLM

AutoConfig.register("granite_loop", LoopedGraniteConfig, exist_ok=True)
AutoModelForCausalLM.register(LoopedGraniteConfig, LoopedGraniteForCausalLM, exist_ok=True)
