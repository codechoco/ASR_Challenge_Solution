# ASR Fellowship Challenge - Adapter-Based Fine-Tuning

## Description
Solution pour le ASR Fellowship Challenge utilisant le fine-tuning par adapters pour les langues low-resource.

## Architecture
- Modèle base: Wav2Vec2-XLS-R-300M (gelé)
- Adapters: Bottleneck avec connexions résiduelles
- Paramètres entraînables: < 0.1% du modèle total

## Installation
```bash
pip install -r requirements.txt