import numpy as np
from openpyxl import Workbook
import pandas as pd
import os
import time
from sklearn.metrics import accuracy_score
import time


def test_then_train(model, data, labels, batch_size=100):
    """
    Standardized test-then-train pipeline for streaming instance selection.
    """
    metrics_table = []
    cpu_time_table = []
    num_instances = len(data)

    for start_idx in range(0, num_instances, batch_size):
        end_idx = min(start_idx + batch_size, num_instances)
        batch_data = data[start_idx:end_idx]
        batch_labels = labels[start_idx:end_idx]

        # 1. Performance Measurement Start
        start_time = time.perf_counter()

        # 2. Test Before Train
        # Check if model has any instances to predict with
        active_len = 0
        if hasattr(model, "get_active_set_length"):
            active_len = model.get_active_set_length()
        elif hasattr(model, "concept_description") and model.concept_description is not None:
            active_len = len(model.concept_description)

        if active_len > 0:
            predictions = model.predict(batch_data)
            # Ensure types match for accuracy_score
            y_true = np.array(batch_labels).flatten().astype(int)
            y_pred = np.array(predictions).flatten().astype(int)
            accuracy = accuracy_score(y_true, y_pred)
        else:
            accuracy = 0.0

        # 3. Train on current batch
        if hasattr(model, "fit"):
            model.fit(batch_data, batch_labels)
        elif hasattr(model, "fit_batch"):
            model.fit_batch(batch_data, batch_labels)
        else:
            raise AttributeError(f"Model {type(model).__name__} lacks a fit method.")

        # 4. Performance Measurement End
        end_time = time.perf_counter()
        cpu_time_ms = (end_time - start_time) * 1000

        # 5. Metrics Calculation
        # Re-check active length after fitting
        if hasattr(model, "get_active_set_length"):
            current_active = model.get_active_set_length()
        else:
            current_active = len(model.concept_description)

        reduction_rate = 1 - (current_active / num_instances)

        metrics_table.append({
            "Batch Start": start_idx,
            "Batch End": end_idx,
            "Accuracy": float(accuracy),
            "Reduction Rate": float(reduction_rate),
            "Active Set Length": int(current_active)
        })

        cpu_time_table.append({
            "Batch Start": start_idx,
            "Batch End": end_idx,
            "CPU Time (ms)": float(cpu_time_ms)
        })

    return metrics_table, cpu_time_table

def combine_datasets(results_folder, output_file):
    """
    Reads all Excel files in the given folder and merges them into a single Excel file.
    Each dataset (Excel file) is separated by a blank row in the final file, and a 'Dataset' column
    is added to identify which dataset the rows came from.

    Parameters:
    - results_folder: Folder where the individual dataset Excel files are located.
    - output_file: Path to the final combined Excel file.
    """
    all_data = []

    # Loop over all Excel files in the directory
    for file in os.listdir(results_folder):
        if file.endswith(".xlsx"):
            file_path = os.path.join(results_folder, file)
            # Read the Excel file into a DataFrame
            df = pd.read_excel(file_path)

            # Add a 'Dataset' column to identify which dataset the rows came from (remove extension)
            dataset_name = os.path.splitext(file)[0]
            df['Dataset'] = dataset_name

            # Append a blank row DataFrame to separate this dataset from the next
            # We'll do this by appending df and then a single blank row df.
            all_data.append(df)
            # Create a single blank row using headers, but all values as None
            blank_row = pd.DataFrame({col: [None] for col in df.columns})
            all_data.append(blank_row)

    # Concatenate all data
    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        # Remove trailing blank row if it exists
        if final_df.iloc[-1].isnull().all():
            final_df = final_df.iloc[:-1]

        # Write to Excel
        final_df.to_excel(output_file, index=False)
        print(f"Combined dataset saved to {output_file}")
    else:
        print("No Excel files found in directory.")


# Example usage:
# combine_datasets("./Results/DRHC", "./Results/DRHC/combined_datasets.xlsx")

def print_average_accuracy(results_folder):
    """
    Reads all Excel files in the given folder, calculates the average accuracy from each file,
    and prints the results.

    Parameters:
    - results_folder: Folder where the individual dataset Excel files are located.
    """
    # Loop over all Excel files in the directory
    for file in os.listdir(results_folder):
        if file.endswith(".xlsx"):
            file_path = os.path.join(results_folder, file)

            # Read the Excel file into a DataFrame
            df = pd.read_excel(file_path)

            # Ensure the 'Accuracy' column exists before calculating
            if 'Accuracy' in df.columns:
                avg_accuracy = df['Accuracy'].mean()
                dataset_name = os.path.splitext(file)[0]
                print(
                    f"Dataset: {dataset_name}, Average Accuracy: {avg_accuracy:.4f}")
            else:
                print(
                    f"Dataset: {file} does not contain an 'Accuracy' column.")

# Example usage:
# print_average_accuracy("./Results/DRHC")


def save_results_to_excel(results, algorithm, cpu_time_metrics=None):
    """Saves metrics to the Results folder."""
    results_folder = "./Results"
    alg_folder = os.path.join(results_folder, algorithm)
    os.makedirs(alg_folder, exist_ok=True)

    results_filename = os.path.join(alg_folder, f"{algorithm}_results.xlsx")
    
    if results:
        df = pd.DataFrame(results)
        df.to_excel(results_filename, index=False)
        print(f"Results saved to {results_filename}")

    if cpu_time_metrics:
        cpu_filename = os.path.join(alg_folder, f"{algorithm}_cpu_time.xlsx")
        df_cpu = pd.DataFrame(cpu_time_metrics)
        df_cpu.to_excel(cpu_filename, index=False)
        print(f"CPU Time metrics saved to {cpu_filename}")

