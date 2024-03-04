import os
import pandas as pd

def merge_csv_files(root_folder, output_filename):
    merged_df = pd.DataFrame()

    for foldername, subfolders, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.endswith('.csv'):
                file_path = os.path.join(foldername, filename)
                df = pd.read_csv(file_path)
                merged_df = pd.concat([merged_df, df], ignore_index=True)

    merged_df.to_csv(output_filename, index=False)
    print(f'I CSV sono stati uniti con successo in {output_filename}')

root_folder_path = '/Users/alicebizzarri/Downloads/ACI-IoT-2023'
output_file_name = 'merged_data.csv'

merge_csv_files(root_folder_path, output_file_name)
