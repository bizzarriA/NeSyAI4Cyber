import os
import shutil

def move_pcap_files(root_folder, output_folder):
    # Crea la cartella di output se non esiste già
    os.makedirs(output_folder, exist_ok=True)

    # Itera attraverso tutte le sottocartelle e file PCAP
    for foldername, subfolders, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.endswith('.pcap'):
                file_path = os.path.join(foldername, filename)
                # Crea il percorso di destinazione nella cartella di output
                destination_path = os.path.join(output_folder, filename)
                # Sposta il file nella cartella di output
                shutil.move(file_path, destination_path)
                print(f'File {filename} spostato con successo')

# Specifica il percorso della cartella radice e il nome della cartella di output
root_folder_path = '/Users/alicebizzarri/Downloads/ACI-IoT-2023'
output_folder_name = '../dataset/ACI_pcap'

# Chiama la funzione per spostare i file PCAP
move_pcap_files(root_folder_path, output_folder_name)
