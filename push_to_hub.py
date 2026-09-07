from huggingface_hub import HfApi

api = HfApi(token='')

api.create_repo(
    repo_id="vishnu-vizz/nllb-telugu-gondi",
    repo_type="model",
    exist_ok=True,
)

api.upload_folder(
    folder_path="./nllb/adapters/nllb_telgon_20260624_144057/merged_full_model",
    repo_id="vishnu-vizz/nllb-telugu-gondi",
    repo_type="model",
)
