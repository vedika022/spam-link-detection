import kagglehub
from pathlib import Path

# Download latest version
def main():

    output_path = Path('data/raw')
    if output_path.exists():
        print("Dataset downloaded successfully ! ")
        return
    
    kagglehub.dataset_download("sid321axn/malicious-urls-dataset",output_dir=output_path)
    print(" \n Dataset downloaded successfully !")
    return

# if __name__ == main :
main()