import os
import pandas as pd

def merge_csv_files(root_folder, output_filename):
    # Inizializza un DataFrame vuoto
    merged_df = pd.DataFrame()

    # Itera attraverso tutte le sottocartelle e file CSV
    for foldername, subfolders, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.endswith('.csv'):
                file_path = os.path.join(foldername, filename)
                # Leggi il file CSV e uniscilo al DataFrame principale
                df = pd.read_csv(file_path)
                merged_df = pd.concat([merged_df, df], ignore_index=True)

    # Salva il DataFrame unificato in un nuovo file CSV
    merged_df.to_csv(output_filename, index=False)
    print(f'I CSV sono stati uniti con successo in {output_filename}')

# Specifica il percorso della cartella radice e il nome del file di output
root_folder_path = '/Users/alicebizzarri/Downloads/ACI-IoT-2023'
output_file_name = 'merged_data.csv'

# Chiama la funzione per unire i CSV
merge_csv_files(root_folder_path, output_file_name)
