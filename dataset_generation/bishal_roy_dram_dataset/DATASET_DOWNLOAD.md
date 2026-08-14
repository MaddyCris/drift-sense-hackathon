# DRAM Dataset Download

The complete synthetic DRAM registration dataset contains 5,000 reference images, 5,000 search images, 5,000 debug previews, and `labels.csv`.

Download the ZIP archive from Google Drive:

https://drive.google.com/drive/project/144l8ufNjXBJK2IyqUY2KW_pRMUN_Rmdh?usp=sharing

The archive is approximately 6.1 GB. Extract it into this folder so that the generated files are available under `dataset/reference`, `dataset/search`, `dataset/debug_preview`, and `dataset/labels`.

The Python generator in `src` is append-only. It preserves existing generated samples and produces clean grayscale references with progressively harder search-only capture degradation.
