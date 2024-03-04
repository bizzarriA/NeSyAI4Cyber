import os
import shutil

def move_pcap_files(root_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for foldername, subfolders, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.endswith('.pcap'):
                file_path = os.path.join(foldername, filename)
                destination_path = os.path.join(output_folder, filename)
                shutil.move(file_path, destination_path)
                print(f'File {filename} spostato con successo')

root_folder_path = '/Users/alicebizzarri/Downloads/ACI-IoT-2023'
output_folder_name = '../dataset/ACI_pcap'

move_pcap_files(root_folder_path, output_folder_name)
