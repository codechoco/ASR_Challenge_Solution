from train_asr_adapter import ASRAdapterTrainer
from generate_submission import SubmissionGenerator

def main():
    print("ASR FELLOWSHIP CHALLENGE - PROCESSUS COMPLET")
    
    # Phase d'entraînement
    print("\n ENTRAÎNEMENT DES ADAPTERS")
    trainer = ASRAdapterTrainer()
    results = trainer.train()
    
    # Génération des fichiers
    print("\n GÉNÉRATION DES FICHIERS")
    test_files = [f"audio_{i:06d}.wav" for i in range(1, 21)]
    generator = SubmissionGenerator()
    generator.generate_all_files(test_files)
    
    print("\n PROCESSUS TERMINÉ - PRÊT POUR SOUMISSION")

if __name__ == "__main__":
    main()