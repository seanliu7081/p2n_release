from src.common.checkpoint_compat import load_checkpoint
import torch
import dill
import hydra
from src.common.hydra_util import register_new_resolvers
from src.common.action_frame import checkpoint_action_frame, require_action_frame
from src.model.common.module_attr_mixin import ModuleAttrMixin
from typing import Optional


class BaseTokenizer(ModuleAttrMixin):

    @classmethod
    def from_checkpoint(cls, 
        checkpoint: str, 
        output_dir: Optional[str] = None,
        return_configuration: bool = False,
        expected_action_frame: Optional[str] = 'world',
    ):
        """Load a trained tokenizer.

        expected_action_frame guards Stage-2 consumers, which feed world-frame
        actions: a checkpoint trained in another frame raises. Pass None to
        load any frame (e.g. for offline evaluation of Stage 1).
        """
        with open(checkpoint, 'rb') as stream:
            payload = load_checkpoint(stream, pickle_module=dill, map_location='cpu')
        cfg = payload['cfg']
        register_new_resolvers()
        where = f'Tokenizer checkpoint {checkpoint}'
        require_action_frame(checkpoint_action_frame(payload), expected_action_frame, where)
        tokenizer = hydra.utils.instantiate(cfg.tokenizer)
        require_action_frame(tokenizer, expected_action_frame, where)
        state_key = 'ema_model' if getattr(cfg.training, 'use_ema', False) else 'model'
        tokenizer.load_state_dict(payload['state_dicts'][state_key])
        tokenizer.eval()
        tokenizer.checkpoint_metadata = payload.get('metadata')

        if return_configuration:
            return tokenizer, cfg
        else:
            return tokenizer
    
    def get_optimizer(self, *args, **kwargs) -> torch.optim.Optimizer:
        raise NotImplementedError
    
    def set_normalizer(self, *args, **kwargs):
        raise NotImplementedError
    
    def encode(self, *args, **kwargs):
        raise NotImplementedError
    
    def decode(self, *args, **kwargs):
        raise NotImplementedError
    
    def autoencode(self, *args, **kwargs):
        raise NotImplementedError
    
    def tokenize(self, *args, **kwargs):
        raise NotImplementedError
    
    def detokenize(self, *args, **kwargs):
        raise NotImplementedError
    