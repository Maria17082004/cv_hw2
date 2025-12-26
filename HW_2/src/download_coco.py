import os
import urllib.request
import zipfile
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def download_coco(data_root='data/coco'):
    os.makedirs(data_root, exist_ok=True)
    
    urls = {
        'train2017.zip': 'http://images.cocodataset.org/zips/train2017.zip',
        'val2017.zip': 'http://images.cocodataset.org/zips/val2017.zip',
        'annotations_trainval2017.zip': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
    }
    
    for filename, url in urls.items():
        filepath = os.path.join(data_root, filename)
        
        if not os.path.exists(filepath):
            print(f'Downloading {filename}...')
            download_url(url, filepath)
            
            print(f'Extracting {filename}...')
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(data_root)
            
            os.remove(filepath)
            print(f'{filename} extracted and removed')
        else:
            print(f'{filename} already exists, skipping')
    
    print('COCO dataset downloaded successfully!')


if __name__ == '__main__':
    download_coco()

