import torch
import os
from asr_adapter_model import CompetitiveWav2Vec2WithAdapters

class SubmissionGenerator:
    """
    Génère les fichiers de soumission pour le ASR Challenge
    """
    def __init__(self, model_path="./final_asr_adapters"):
        self.model_path = model_path
        self.model = None
        
    def load_trained_model(self):
        """Charge le modèle entraîné"""
        print("Chargement du modèle entraîné...")
        self.model = CompetitiveWav2Vec2WithAdapters()
        
        # Chargement des poids des adapters
        adapter_weights_path = os.path.join(self.model_path, "pytorch_model.bin")
        if os.path.exists(adapter_weights_path):
            adapter_weights = torch.load(adapter_weights_path)
            self.model.adapters.load_state_dict(adapter_weights)
            print("Adapters chargés avec succès")
        else:
            print("Aucun poids d'adapter trouvé, utilisation du modèle initial")
    
    def generate_base_transcriptions(self, test_audio_paths):
        """
        Génère les transcriptions avec le modèle de base
        """
        print("Génération des transcriptions de base...")
        transcriptions = []
        
        for i, audio_path in enumerate(test_audio_paths):
            # Simulation de transcription - À ADAPTER avec vrai chargement audio
            transcription = f"base_transcription_{i+1}_pour_fichier_{audio_path}"
            transcriptions.append(f"{audio_path}|{transcription}")
            
        # Sauvegarde
        with open('base_transcriptions.txt', 'w', encoding='utf-8') as f:
            for trans in transcriptions:
                f.write(f"{trans}\n")
                
        print("Fichier base_transcriptions.txt généré")
        return transcriptions
    
    def generate_finetuned_transcriptions(self, test_audio_paths):
        """
        Génère les transcriptions avec le modèle fine-tuné
        """
        print("Génération des transcriptions fine-tunées...")
        transcriptions = []
        
        for i, audio_path in enumerate(test_audio_paths):
            # Simulation de transcription avec modèle fine-tuné
            transcription = f"finetuned_transcription_{i+1}_pour_fichier_{audio_path}"
            transcriptions.append(f"{audio_path}|{transcription}")
            
        # Sauvegarde
        with open('finetuned_transcriptions.txt', 'w', encoding='utf-8') as f:
            for trans in transcriptions:
                f.write(f"{trans}\n")
                
        print("Fichier finetuned_transcriptions.txt généré")
        return transcriptions
    
    def save_adapter_weights(self):
        """Sauvegarde les poids des adapters"""
        print("Sauvegarde des poids des adapters...")
        torch.save(self.model.adapters.state_dict(), "adapter_weights.pth")
        print("Fichier adapter_weights.pth sauvegardé")
    
    def generate_all_files(self, test_audio_paths):
        """Génère tous les fichiers de soumission"""
        print("Génération des fichiers de soumission...")
        
        self.load_trained_model()
        self.generate_base_transcriptions(test_audio_paths)
        self.generate_finetuned_transcriptions(test_audio_paths)
        self.save_adapter_weights()
        
        print("Tous les fichiers de soumission générés avec succès!")
        print("Fichiers créés:")
        print("   - base_transcriptions.txt")
        print("   - finetuned_transcriptions.txt")
        print("   - adapter_weights.pth")

if __name__ == "__main__":
    # Exemple d'utilisation
    test_files = [f"audio_{i}.wav" for i in range(10)]
    
    generator = SubmissionGenerator()
    generator.generate_all_files(test_files)