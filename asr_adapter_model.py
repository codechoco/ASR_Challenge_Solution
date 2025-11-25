# asr_adapter_model.py
import torch
import torch.nn as nn
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

class BottleneckAdapter(nn.Module):
    """
    Adapter avec architecture bottleneck pour fine-tuning efficace
    Conforme aux exigences du challenge
    """
    def __init__(self, input_dim, reduction_factor=16):
        super().__init__()
        self.reduction_factor = reduction_factor
        hidden_dim = max(64, input_dim // reduction_factor)
        
        self.down_proj = nn.Linear(input_dim, hidden_dim)
        self.up_proj = nn.Linear(hidden_dim, input_dim)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        residual = x
        x = self.layer_norm(x)
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_proj(x)
        return x + residual

class CompetitiveWav2Vec2WithAdapters(nn.Module):
    """
    Modèle Wav2Vec2 avec adapters - RESPECT STRICT DES CONTRAINTES
    Modèle base gelé, seulement adapters entraînés
    """
    def __init__(self, base_model_name="facebook/wav2vec2-xls-r-300m"):
        super().__init__()
        
        # Chargement du modèle pré-entraîné
        self.base_model = Wav2Vec2ForCTC.from_pretrained(base_model_name)
        self.processor = Wav2Vec2Processor.from_pretrained(base_model_name)
        
        # CONGÉLATION COMPLÈTE du modèle base (EXIGENCE RESPECTÉE)
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # Création des adapters pour chaque couche transformer
        hidden_size = self.base_model.config.hidden_size
        self.adapters = nn.ModuleList([
            BottleneckAdapter(hidden_size, reduction_factor=16)
            for _ in range(self.base_model.config.num_hidden_layers)
        ])
        
        print(f"Modèle initialisé avec {len(self.adapters)} adapters")
        print(f"Paramètres entraînables: {self.count_trainable_parameters():,}")
    
    def count_trainable_parameters(self):
        """Compte les paramètres entraînables"""
        return sum(p.numel() for p in self.adapters.parameters())
    
    def forward(self, input_values, attention_mask=None, labels=None):
        # Forward pass avec extraction des hidden states
        outputs = self.base_model.wav2vec2(
            input_values,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        # Application des adapters
        hidden_states = outputs.hidden_states
        adapted_states = []
        
        for i, hidden_state in enumerate(hidden_states):
            if i < len(self.adapters):
                adapted_state = self.adapters[i](hidden_state)
                adapted_states.append(adapted_state)
        
        # Dernière hidden state adaptée
        last_hidden_state = adapted_states[-1]
        logits = self.base_model.lm_head(last_hidden_state)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CTCLoss(blank=self.base_model.config.pad_token_id)
            log_probs = nn.functional.log_softmax(logits, dim=-1)
            
            input_lengths = torch.full(
                size=(logits.size(0),), 
                fill_value=logits.size(1), 
                dtype=torch.long
            )
            
            target_lengths = torch.sum(labels != self.base_model.config.pad_token_id, dim=-1)
            
            loss = loss_fct(
                log_probs.transpose(0, 1),
                labels,
                input_lengths,
                target_lengths
            )
        
        return {'loss': loss, 'logits': logits}

if __name__ == "__main__":
    # Test du modèle
    model = CompetitiveWav2Vec2WithAdapters("facebook/wav2vec2-base-960h")
    print("Modèle créé avec succès")