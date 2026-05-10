import pandas as pd
from src.ingestion.loader import DataLoader
from src.retrieval.retriever import MedicalRetriever
from src.generation.generator import MedicalGenerator
from src.utils.config import Config

def evaluate_system():
    print("--- Starting Evaluation Process ---")
    
    # 1. Initialize components
    loader = DataLoader()
    retriever = MedicalRetriever()
    generator = MedicalGenerator()
    
    # 2. Load test data
    test_df = loader.load_test_data()
    if test_df is None:
        print("Error: Could not load test data.")
        return

    results = []
    
    # To avoid spending too many tokens/time, we evaluate a subset (e.g., first 20)
    # You can change this to test the whole set
    test_subset = test_df.head(20)
    print(f"Evaluating {len(test_subset)} samples...")

    for idx, row in test_subset.iterrows():
        question = row['q_body']
        ground_truth = row['a_body']
        
        print(f"Processing sample {idx+1}/{len(test_subset)}...")
        
        try:
            # Retrieval
            docs = retriever.retrieve(question)
            # Generation
            answer = generator.generate_answer(question, docs)
            
            results.append({
                "id": idx,
                "question": question,
                "ground_truth": ground_truth,
                "generated_answer": answer
            })
        except Exception as e:
            print(f"Error on sample {idx}: {e}")
            results.append({
                "id": idx,
                "question": question,
                "ground_truth": ground_truth,
                "generated_answer": f"ERROR: {str(e)}"
            })

    # 3. Save results to a CSV for manual review
    output_path = "data/evaluation_results.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\nEvaluation complete! Results saved to: {output_path}")
    print("You can now compare the ground truth vs the generated answers.")

if __name__ == "__main__":
    evaluate_system()
