from pathlib import Path

def get_config():
    return {
        'batch_size': 8, 
          # For 32-B, Processing Epoch: 0: 0% 0/910 [00:01, loss=9.975]
          # CUDA out of memory.
          # Tried to allocate 908.00 MiB.

          # GPU total capacity: 14.56 GiB
          # Free: 757.81 MiB
          # PyTorch allocated: 13.62 GiB
        'num_epochs': 25,
        'learning_rate': 1e-4,
        'seq_len': 350,
        'd_model': 512,
        'lang_src': "en",
        'lang_tgt': "it",
        'model_basename': "tmodel_",
        'preload': None,
        'model_folder': '/content/drive/MyDrive/transformer/weights',
        'tokenizer_file': '/content/drive/MyDrive/transformer/tokenizers/tokenizer_{0}.json',
        'experiment_name': '/content/drive/MyDrive/transformer/runs/tmodel',
    }

def get_weights_file_path(config, epoch: str):
    model_folder = config["model_folder"]
    model_basename = config["model_basename"]
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)