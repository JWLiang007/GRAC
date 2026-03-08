# Dataset utils and dataloaders

import glob
import hashlib
import logging
import os
import random
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import ExifTags
from torch.utils.data import Dataset
from tqdm import tqdm

from utils.general import xywhn2xyxy, segments2boxes
import utils.nmr_test as nmr
from utils.renderer import Renderer
from torchvision.transforms.functional import to_tensor


def mix_image(UV_optim, mask, origin_image):
    return (1 - mask) * origin_image + mask * torch.clamp(UV_optim, 0, 1)


# Parameters
help_url = 'https://github.com/ultralytics/yolov3/wiki/Train-Custom-Data'
img_formats = ['bmp', 'jpg', 'jpeg', 'png', 'tif', 'tiff', 'dng', 'webp', 'mpo']  # acceptable image suffixes
logger = logging.getLogger(__name__)

# Get orientation exif tag
for orientation in ExifTags.TAGS.keys():
    if ExifTags.TAGS[orientation] == 'Orientation':
        break


def get_hash(paths):
    # Returns a single hash value of a list of paths (files or dirs)
    size = sum(os.path.getsize(p) for p in paths if os.path.exists(p))  # sizes
    h = hashlib.md5(str(size).encode())  # hash sizes
    h.update(''.join(paths).encode())  # hash paths
    return h.hexdigest()  # return hash


def exif_size(img):
    # Returns exif-corrected PIL size
    s = img.size  # (width, height)
    try:
        rotation = dict(img._getexif().items())[orientation]
        if rotation == 6:  # rotation 270
            s = (s[1], s[0])
        elif rotation == 8:  # rotation 90
            s = (s[1], s[0])
    except Exception:
        pass

    return s


def create_dataloader(
    path,
    imgsz,
    batch_size,
    stride,
    faces,
    texture_size,
    vertices,
    opt,
    hyp=None,
    augment=False,
    cache=False,
    pad=0.0,
    rect=False,
    rank=-1,
    world_size=1,
    workers=8,
    image_weights=False,
    quad=False,
    prefix='',
    ret_mask=False,
    phase='training',
    obj_file=None,
    mask_image=None,
    UV_origin=None,
    k_size=None,
):

    dataset = LoadImagesAndLabels(
        path,
        faces,
        texture_size,
        vertices,
        imgsz,
        batch_size,
        augment=augment,
        hyp=hyp,
        rect=rect,
        cache_images=cache,
        single_cls=False,
        stride=int(stride),
        pad=pad,
        image_weights=image_weights,
        prefix=prefix,
        ret_mask=ret_mask,
        phase=phase,
        obj_file=obj_file,
        mask_image=mask_image,
        UV_origin=UV_origin,
        k_size=k_size,
    )

    batch_size = min(batch_size, len(dataset))
    nw = min([os.cpu_count() // world_size, batch_size if batch_size > 1 else 0, workers])
    sampler = None
    loader = InfiniteDataLoader  # Use InfiniteDataLoader instead of DataLoader
    dataloader = loader(dataset,
                        batch_size=batch_size,
                        num_workers=nw,
                        sampler=sampler,
                        pin_memory=False,
                        shuffle=False,
                        collate_fn=LoadImagesAndLabels.collate_fn4 if quad else LoadImagesAndLabels.collate_fn)
    return dataloader, dataset


class InfiniteDataLoader(torch.utils.data.dataloader.DataLoader):
    """ Dataloader that reuses workers

    Uses same syntax as vanilla DataLoader
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, 'batch_sampler', _RepeatSampler(self.batch_sampler))
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)


class _RepeatSampler(object):
    """ Sampler that repeats forever

    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)


def img2label_paths(img_paths, phase='training'):
    # Define label paths as a function of image paths
    if phase == 'training':
        sa, sb = os.sep + 'train' + os.sep, os.sep + 'train_label' + os.sep  # /images/, /labels/ substrings
    else:
        sa, sb = os.sep + 'test' + os.sep, os.sep + 'test_label' + os.sep  # /images/, /labels/ substrings
    return ['txt'.join(x.replace(sa, sb, 1).rsplit(x.split('.')[-1], 1)) for x in img_paths]



class LoadImagesAndLabels(Dataset):  # for training/testing
    def __init__(
        self,
        path,
        faces,
        texture_size,
        vertices,
        img_size=640,
        batch_size=16,
        augment=False,
        hyp=None,
        rect=False,
        image_weights=False,
        cache_images=False,
        single_cls=False,
        stride=32,
        pad=0.0,
        prefix='',
        ret_mask=False,
        phase='training',
        obj_file=None,
        mask_image=None,
        UV_origin=None,
        k_size=None,
    ):
        self.img_size = img_size
        self.augment = augment
        self.hyp = hyp
        self.image_weights = image_weights
        self.rect = False if image_weights else rect
        self.stride = stride
        self.path = path
        self.phase = phase
        try:
            f = []  # image files
            for p in path if isinstance(path, list) else [path]:
                p = Path(p)  # os-agnostic
                if p.is_dir():  # dir
                    f += glob.glob(str(p / '**' / '*.*'), recursive=True)
                    # f = list(p.rglob('**/*.*'))  # pathlib
                elif p.is_file():  # file
                    with open(p, 'r') as t:
                        t = t.read().strip().splitlines()
                        parent = str(p.parent) + os.sep
                        f += [x.replace('./', parent) if x.startswith('./') else x for x in t]  # local to global path
                        # f += [p.parent / x.lstrip(os.sep) for x in t]  # local to global path (pathlib)
                else:
                    raise Exception(f'{prefix}{p} does not exist')
            self.trans_files = sorted([x.replace('/', os.sep) for x in f if x.split('.')[-1].lower() in img_formats + ['npz']])
            # self.img_files = sorted([x for x in f if x.suffix[1:].lower() in img_formats])  # pathlib
            assert self.trans_files, f'{prefix}No images found'
        except Exception as e:
            raise Exception(f'{prefix}Error loading data from {path}: {e}\nSee {help_url}')

        # Check cache
        # self.trans_files = img2trans_paths(self.img_files, phase)
        self.label_files = img2label_paths(self.trans_files, phase)  # labels
        cache_path = (p if p.is_file() else Path(self.label_files[0]).parent).with_suffix('.cache')  # cached labels
        if cache_path.is_file():
            cache, exists = torch.load(cache_path), True  # load
            # if cache['hash'] != get_hash(self.label_files + self.img_files):  # changed
            #     cache, exists = self.cache_labels(cache_path, prefix), False  # re-cache
        else:
            cache, exists = self.cache_labels(cache_path, prefix), False  # cache

        # Display cache
        nf, nm, ne, nc, n = cache.pop('results')  # found, missing, empty, corrupted, total
        if exists:
            d = f"Scanning '{cache_path}' images and labels... {nf} found, {nm} missing, {ne} empty, {nc} corrupted"
            tqdm(None, desc=prefix + d, total=n, initial=n)  # display cache results
        assert nf > 0 or not augment, f'{prefix}No labels in {cache_path}. Can not train without labels. See {help_url}'

        # Read cache
        # cache.pop('hash')  # remove hash
        # cache.pop('version')  # remove version
        if phase == 'training':
            [cache.pop(k) for k in ('hash', 'version')]  # remove items
            # [cache.pop(k) for k in ('hash', 'version', 'msgs')]  # remove items
        else:
            [cache.pop(k) for k in ('hash', 'version')]  # remove items
        labels, = zip(*cache.values())
        self.labels = list(labels)
        # self.shapes = np.array(shapes, dtype=np.float64)
        # self.img_files = list(cache.keys())  # update
        self.label_files = img2label_paths(cache.keys(), phase)  # update
        if single_cls:
            for x in self.labels:
                x[:, 0] = 0

        n = len(self.labels)  # number of images
        bi = np.floor(np.arange(n) / batch_size).astype(int)  # batch index
        nb = bi[-1] + 1  # number of batches
        self.batch = bi  # batch index of image
        self.n = n
        self.indices = range(n)

        # Cache images into memory for faster training (WARNING: large datasets may exceed system RAM)
        self.imgs = [None] * n
        if cache_images:
            gb = 0  # Gigabytes of cached images
            self.img_hw0, self.img_hw = [None] * n, [None] * n
            results = ThreadPool(8).imap(lambda x: load_image(*x), zip(repeat(self), range(n)))  # 8 threads
            pbar = tqdm(enumerate(results), total=n)
            for i, x in pbar:
                self.imgs[i], self.img_hw0[i], self.img_hw[i] = x  # img, hw_original, hw_resized = load_image(self, i)
                gb += self.imgs[i].nbytes
                pbar.desc = f'{prefix}Caching images ({gb / 1E9:.1f}GB)'
            pbar.close()
        # renderer
        textures = np.ones((1, faces.shape[0], texture_size, texture_size, texture_size, 3), 'float32')
        self.device = faces.device
        self.textures = torch.from_numpy(textures).to(self.device)
        self.faces_var = faces[None, :, :]

        self.vertices_var = vertices[None, :, :]
        self.mask_renderer = nmr.NeuralRenderer(img_size=img_size).to(self.device)
        self.mask_renderer.renderer.renderer.camera_mode = "look_at"
        self.mask_renderer.renderer.renderer.light_direction = [0, 0, 1]
        self.mask_renderer.renderer.renderer.camera_up = [0, 0, 1]
        self.mask_renderer.renderer.renderer.background_color = [1, 1, 1]
        self.ret_mask = ret_mask
        
        self.obje_file = obj_file
        self.renderer = Renderer(obj_file, (self.img_size, self.img_size))
        self.uv_textures = None
        self.UV_origin = UV_origin
        self.mask_image = mask_image
        self.k_size = k_size

        

    def cache_labels(self, path=Path('./labels.cache'), prefix=''):
        # Cache dataset labels, check images and read shapes
        x = {}  # dict
        nm, nf, ne, nc = 0, 0, 0, 0  # number missing, found, empty, duplicate
        pbar = tqdm(zip(self.label_files, self.trans_files), desc='Scanning images', total=len(self.trans_files))
        for i, (lb_file, tran_file) in enumerate(pbar):
            try:
                # verify trans
                assert os.path.isfile(tran_file)

                # verify labels
                if os.path.isfile(lb_file):
                    nf += 1  # label found
                    with open(lb_file, 'r') as f:
                        l = [x.split() for x in f.read().strip().splitlines() if len(x)]
                        if any([len(x) > 8 for x in l]):  # is segment
                            classes = np.array([x[0] for x in l], dtype=np.float32)
                            segments = [np.array(x[1:], dtype=np.float32).reshape(-1, 2) for x in l]  # (cls, xy1...)
                            l = np.concatenate((classes.reshape(-1, 1), segments2boxes(segments)), 1)  # (cls, xywh)
                        l = np.array(l, dtype=np.float32)
                    if len(l):
                        assert l.shape[1] == 5, 'labels require 5 columns each'
                        assert (l >= 0).all(), 'negative labels'
                        assert (l[:, 1:] <= 1).all(), 'non-normalized or out of bounds coordinate labels'
                        assert np.unique(l, axis=0).shape[0] == l.shape[0], 'duplicate labels'
                    else:
                        ne += 1  # label empty
                        l = np.zeros((0, 5), dtype=np.float32)
                else:
                    nm += 1  # label missing
                    l = np.zeros((0, 5), dtype=np.float32)
                x[tran_file] = [l]
            except Exception as e:
                nc += 1
                logging.info(f'{prefix}WARNING: Ignoring corrupted image and/or label {tran_file}: {e}')

            pbar.desc = f"{prefix}Scanning '{path.parent / path.stem}' images and labels... " \
                        f"{nf} found, {nm} missing, {ne} empty, {nc} corrupted"
        pbar.close()

        if nf == 0:
            logging.info(f'{prefix}WARNING: No labels found in {path}. See {help_url}')

        x['hash'] = get_hash(self.label_files )
        x['results'] = nf, nm, ne, nc, i + 1
        x['version'] = 0.2  # cache version
        try:
            torch.save(x, path)  # save cache for next time
            logging.info(f'{prefix}New cache created: {path}')
        except Exception as e:
            logging.info(f'{prefix}WARNING: Cache directory {path.parent} is not writeable: {e}')  # path not writeable
        return x

    def set_textures(self, textures):
        self.textures = textures

    def __len__(self):
        return len(self.trans_files)

    def set_textures_255(self, textures_255):
        self.textures_255 = textures_255

    def __getitem__(self, index):

        np.random.seed(index)
        random.seed(index)
        torch.manual_seed(index) 
        if torch.cuda.is_available():
            torch.cuda.manual_seed(index)
        
        img_ori, (h0, w0), (h, w), (veh_trans, cam_trans, sun_loc) = load_image(self, index)
        tsl_y = 0
        if 'phy_multi_weather_new_day_right' in self.path:
            img_ori = cv2.cvtColor(img_ori, cv2.COLOR_BGR2RGB)
            tsl_y = -0
        elif 'car_asset_E2E/pytorch3d_Etron.obj' in self.obje_file:
            tsl_y = 0.85
        
        warp = self.renderer.render(1, cam_trans=cam_trans, tsl_y=tsl_y, sun_loc=sun_loc)
        
        uv = (warp[0] - 0.5) * 2
        mask = to_tensor((uv != -1)[0].any(-1).astype(np.uint8) * 255).unsqueeze(0).to(self.device)
        
        k_size = self.k_size
        if self.k_size == -1:
            k_size = 2 ** random.randint(2, 5)
        pool_texture = F.avg_pool2d(self.uv_textures, kernel_size=k_size, stride=k_size)
        pool_texture = F.interpolate(pool_texture, size=self.uv_textures.shape[-2:], mode='nearest')
        pool_texture = mix_image(pool_texture, self.mask_image, self.UV_origin)
        
        std_images = F.grid_sample(torch.flip(pool_texture, [-2]), torch.from_numpy(uv).to(self.device))
        _img_ori = to_tensor(img_ori).unsqueeze(0).to(self.device)
        
        

        lum = torch.from_numpy(warp[1][::-1, ::1].copy()).unsqueeze(0).to(self.device)
        assert len(warp) == 4 
        lum_covt = torch.from_numpy(warp[3][::-1, ::1].copy()).unsqueeze(0).to(self.device)
        std_images = torch.clamp(std_images * lum + std_images * lum_covt, 0, 1)            
            
        
        img = (1 - mask) * _img_ori + std_images * mask
        
        # Letterbox
        shape = self.batch_shapes[self.batch[index]] if self.rect else self.img_size  # final letterboxed shape
        img_ori, ratio, pad = letterbox(img_ori, shape, auto=False, scaleup=self.augment)
        
        labels = self.labels[index].copy()  # xywh format
        if labels.size:  # normalized xywh to pixel xyxy format
            labels[:, 1:] = xywhn2xyxy(labels[:, 1:], ratio[0] * w, ratio[1] * h, padw=pad[0], padh=pad[1])

        nl = len(labels)  # number of labels
        # if nl:
        #     labels[:, 1:5] = xyxy2xywhn(labels[:, 1:5], w=img_ori.shape[1], h=img_ori.shape[0])  # xyxy to xywh normalized

        labels_out = torch.zeros((nl, 5))
        if nl:
            labels_out[:, :] = torch.from_numpy(labels)
        
        # if index % 2 == 0:
        #     img = self.gaussianblur(img)
        img = img * 255.
        # Image.fromarray(np.uint8( img.squeeze().cpu().data.numpy().transpose(1, 2, 0))).save(self.img_files[index].replace('train_new','ours'))
        # if index % 5 == 0:
        #     corrupted_image = np.uint8(img.squeeze().cpu().data.numpy().transpose(1, 2, 0))
        #     corrupted_image = corrupt(corrupted_image, corruption_number=random.randint(0,18), severity=random.randint(1,2))
        #     corrupted_image = torch.from_numpy(np.array(corrupted_image)).to(self.device).permute(2, 0, 1).float()
        #     img = img + (corrupted_image - img) 
        return img.squeeze(0), mask,labels_out, index


    @staticmethod
    def collate_fn(batch):
        img, masks,label,index= zip(*batch)  # transposed
        # for i, l in enumerate(label):
        #     l[:, 0] = i  # add target image index for build_targets()
        return torch.stack(img, 0), torch.stack(masks, 0), torch.stack(label, 0), index

    @staticmethod
    def collate_fn4(batch):
        img, label, path, shapes = zip(*batch)  # transposed
        n = len(shapes) // 4
        img4, label4, path4, shapes4 = [], [], path[:n], shapes[:n]

        ho = torch.tensor([[0., 0, 0, 1, 0, 0]])
        wo = torch.tensor([[0., 0, 1, 0, 0, 0]])
        s = torch.tensor([[1, 1, .5, .5, .5, .5]])  # scale
        for i in range(n):  # zidane torch.zeros(16,3,720,1280)  # BCHW
            i *= 4
            if random.random() < 0.5:
                im = F.interpolate(img[i].unsqueeze(0).float(), scale_factor=2., mode='bilinear', align_corners=False)[
                    0].type(img[i].type())
                l = label[i]
            else:
                im = torch.cat((torch.cat((img[i], img[i + 1]), 1), torch.cat((img[i + 2], img[i + 3]), 1)), 2)
                l = torch.cat((label[i], label[i + 1] + ho, label[i + 2] + wo, label[i + 3] + ho + wo), 0) * s
            img4.append(im)
            label4.append(l)

        for i, l in enumerate(label4):
            l[:, 0] = i  # add target image index for build_targets()

        return torch.stack(img4, 0), torch.cat(label4, 0), path4, shapes4


def load_image(self, index):

    """
    Load simulated image and location inforamtion
    """

    # loads 1 image from dataset, returns img, original hw, resized hw
    path = self.trans_files[index]
    if self.phase == 'training':
        sa, sb = os.sep + 'train_new' + os.sep, os.sep + 'train' + os.sep  # /images/, /labels/ substrings
    else:
        sa, sb = os.sep + 'test_new' + os.sep, os.sep + 'test' + os.sep  # /images/, /labels/ substrings

    path = sb.join(path.rsplit(sa, 1)).rsplit('.', 1)[0] + '.npz'
    data = np.load(path, allow_pickle=True)  # .item() # .item()      #
    img = data['img']
    # img = img[:, :, ::-1]  # horizontal flip
    # the relation among veh_trans or cam_trans and img
    veh_trans, cam_trans = data['veh_trans'], data['cam_trans']
    sun_loc = data['sun_loc'] if 'sun_loc' in data else None
    # cam_trans[0][2]-=0.81
    
    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]  # orig hw
    r = self.img_size / max(h0, w0)  # ratio
    if r != 1:  # if sizes are not equal
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)),
                         interpolation=cv2.INTER_AREA if r < 1 and not self.augment else cv2.INTER_LINEAR)
    return img, (h0, w0), img.shape[:2], (veh_trans, cam_trans, sun_loc)  # img, hw_original, hw_resized





def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    # Resize and pad image while meeting stride-multiple constraints
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return img, ratio, (dw, dh)


