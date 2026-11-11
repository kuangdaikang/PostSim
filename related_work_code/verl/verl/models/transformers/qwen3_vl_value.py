"""Token values on the real Qwen3-VL backbone, without a vocabulary projection."""

from torch import nn
from transformers.modeling_outputs import TokenClassifierOutput
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLPreTrainedModel


class Qwen3VLForTokenClassification(Qwen3VLPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        if config.num_labels != 1:
            raise ValueError("The Qwen3-VL critic requires one scalar value per token")
        self.model = Qwen3VLModel(config)
        self.score = nn.Linear(config.text_config.hidden_size, 1)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.language_model.embed_tokens = value

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        # The normal verl multimodal patch applies to self.model, including
        # packed positions and DeepStack injection, just as it does for actor.
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                             position_ids=position_ids, **kwargs)
        return TokenClassifierOutput(logits=self.score(outputs.last_hidden_state),
                                     hidden_states=outputs.hidden_states,
                                     attentions=outputs.attentions)
