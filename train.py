
import argparse
import os
import numpy as np

import yaml
from PIL import Image
import torch

from utils.datasets import create_dataloader
import neural_renderer

from neural_renderer.load_obj_differentiable_new import LoadTextures
from mmdet.apis import inference_detector_custom, init_detector
from mmcv.ops.bbox import bbox_overlaps
from mmcv.ops.nms import batched_nms
from tqdm import tqdm
import logging
from datetime import datetime
from utils.general import colorstr


def mix_image(UV_optim, mask,origin_image):
    return (1 - mask) * origin_image + mask *torch.clamp(UV_optim,0,1)








    
def get_logger(log_root):
    # Configure logger
    logger = logging.getLogger('training_logger')
    logger.setLevel(logging.INFO)
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fh = logging.FileHandler(os.path.join(log_root, f'log_{timestamp}.txt'))
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    return logger

def get_loss(model_det, imgs, masks, targets, device, nms_cfg=None, reduction='mean'):
    
    results, rpn_results = inference_detector_custom(model_det, imgs,)# test_pipeline=Compose([]))
    rpn_results = [ None for _ in range(len(results))] if rpn_results is None else rpn_results
    score_loss = 0
    _valid_scores_005 = 0
    _valid_scores_03 = 0
    for j, (res, rpn_res) in enumerate(zip(results,rpn_results)):
        if res.scores.ndim == 1:    # yolo
            _valid_label =torch.logical_and(torch.logical_or(res.labels == 2, res.labels==7), res.scores > 0.05)
            _bboxes = res.bboxes[_valid_label]
            _scores = res.scores[_valid_label]
        elif res.scores.ndim == 2:  # faster rcnn
            _max_score, _labels = res.scores[:,:-1].max(1)
            _valid_label = torch.logical_and(torch.logical_or(_labels == 2, _labels==7), _max_score > 0.05)
            _bboxes =  res.bboxes.view([len(_labels),-1,4])
            _bboxes = _bboxes[_valid_label, _labels[_valid_label] ]
            _scores = res.scores[_valid_label]
        iou = bbox_overlaps(_bboxes, targets[j,:,1:].to(device)) 
        _valid_bbox = iou.max(1)[0] > 0.5
        _scores = _scores[_valid_bbox]
        _bboxes = _bboxes[_valid_bbox]
        if res.scores.ndim == 2:    # faster rcnn
            if len(_bboxes) != 0:
                _ , keep_idx1 =  batched_nms(_bboxes, _scores[:,2], _bboxes.new_zeros(len(_bboxes)),nms_cfg['nms'] )
                if len(keep_idx1) >1:
                    __ , keep_idx1 =  batched_nms(_bboxes[keep_idx1], _scores[keep_idx1,7], _bboxes.new_zeros(len(keep_idx1)),nms_cfg['nms'] )
                # all_idx = torch.cat([keep_idx1,keep_idx2])
                _valid_scores_005 += (_scores[keep_idx1][:,[2,7]] >=0.05).detach().sum()
                _valid_scores_03 += (_scores[keep_idx1][:,[2,7]] >=0.3).detach().sum()
            # _rpn_scores = rpn_res.scores[_valid_label][_valid_bbox]
            # score_loss += ( - (1 -  torch.cat([_scores[:,[2,7]] , _rpn_scores[:,None]], dim =1)).log() ).sum() / ( max(_valid_bbox.sum(),1) * 3)
            score_loss +=  ( - (1 -  torch.cat([_scores[:,[2,7]] ], dim =1)).log() ).sum() / ( max(_valid_bbox.sum(),1) *2)
        elif res.scores.ndim == 1:  # yolo
            if len(_bboxes) != 0:
                _ , keep_idx1 =  batched_nms(_bboxes, _scores, _bboxes.new_zeros(len(_bboxes)),nms_cfg['nms'] )
                _valid_scores_005 += (_scores[keep_idx1] >=0.05).detach().sum()
                _valid_scores_03 += (_scores[keep_idx1]>=0.3).detach().sum()
            score_loss +=  ( - (1 -  _scores).log() ).sum() / ( max(_valid_bbox.sum(),1) )
    if reduction == 'mean':
        score_loss = score_loss / len(results)
    return score_loss, _valid_scores_005, _valid_scores_03
    

def adam_update(grad, m_prev, v_prev, t, alpha=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8):
    # Update first moment estimate m_t
    m_t = beta1 * m_prev + (1 - beta1) * grad

    # Update second moment estimate v_t
    v_t = beta2 * v_prev + (1 - beta2) * grad.pow(2)

    # Compute bias-corrected first moment m_hat
    m_hat = m_t / (1 - beta1 ** t)

    # Compute bias-corrected second moment v_hat
    v_hat = v_t / (1 - beta2 ** t)

    # Compute parameter update
    update = alpha * m_hat / (v_hat.sqrt() + epsilon)

    return update, m_t, v_t

def l2_1_norm(W):
    # W is a 2D PyTorch tensor where each column is a task parameter
    # First compute the L2 norm on each row
    _W = W.view(W.size(0), -1)
    l2_row_norms = torch.norm(_W, p=2, dim=0)
    # Then compute the L1 norm over those L2 norms
    l2_1_norm_value = torch.sum(l2_row_norms)
    return l2_1_norm_value


def train(hyp, opt, device):
    
    # ---------------------------------#
    # -------Yolo-v3 setting-----------#
    # ---------------------------------#
    # Configure
    with open(opt.data) as f:
        data_dict = yaml.safe_load(f) 
    train_path = os.path.join(data_dict['path'], data_dict['train']) 
    
    torch.cuda.set_device(device)
    
    batch_size = opt.batch_size
    # ---------------------------------#
    # -------Load 3D model-------------#
    # ---------------------------------#
    texture_size = opt.texturesize 
    vertices, faces, texture_origin,image,faces_3_2,is_update,wrap_way,bilinear_way = neural_renderer.load_obj_totalUV(filename_obj=opt.obj_file, texture_size=texture_size,load_texture=True, device=device)  
    
    UV_optim=image.detach().clone().requires_grad_(False)
    perturbation = torch.zeros_like(UV_optim, requires_grad=True).to(UV_optim.device)
    
    UV_origin=image.detach().clone().requires_grad_(False)

    optim = torch.optim.Adam([perturbation], lr=opt.lr)
    # optim = torch.optim.SGD([perturbation], lr=opt.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='min', factor=0.5, patience=20, min_lr=4e-3)
    
    mask_image = Image.open(opt.mask_file)#.convert("L")
    mask_image_np = (np.array(mask_image)[:,:,:3][::-1, :, :]/255.).astype(np.float32)
    
    mask_image = torch.from_numpy(mask_image_np).to(device)




    
    model_det = init_detector(opt.config, opt.checkpoint, device=device)
    if hasattr(model_det, 'roi_head'):
        nms_cfg = model_det.roi_head.test_cfg
        model_det.roi_head.test_cfg=None
        img_size = 800
    elif hasattr(model_det, 'test_cfg'):
        nms_cfg = model_det.test_cfg
        model_det.test_cfg=None
        # img_size=min(model_det.cfg._cfg_dict['test_pipeline'][1]['scale'])
        img_size=800
    else:
        raise NotImplementedError('The model does not have a test configuration')
    
    # ---------------------------------#
    # -------Load dataset-------------#
    # ---------------------------------#
    print(f"train_path:{train_path}")
    dataloader, dataset = create_dataloader(train_path, img_size, batch_size, 32, faces, texture_size, vertices, opt,
                                            hyp=hyp, augment=True, cache=False, rank=0,
                                            world_size=1, workers=0,
                                            prefix=colorstr('train: '), ret_mask=True, obj_file=opt.obj_file, mask_image=mask_image.permute([2,0,1])[None], UV_origin=UV_origin.permute([2,0,1])[None], k_size=opt.kernel_size, )


    
    UV_optim_in = mix_image(UV_optim+perturbation, mask_image, UV_origin)
    textures=LoadTextures.apply(UV_optim_in, faces_3_2, texture_origin, is_update,wrap_way,bilinear_way, device)
    dataloader.dataset.uv_textures = UV_optim_in.permute([2,0,1])[None,:,:,:]
    textures=textures.unsqueeze(0)
    dataset.set_textures(textures) 
    
    os.makedirs(opt.log_root, exist_ok=True)
    logger = get_logger(opt.log_root)
    
    total_loss = 0
    det_bbox_005 = 0
    det_bbox_03 = 0
    accumulation_steps = opt.accum  # update gradients every N iterations
    saved_grads = []
    indexs = []
    grad_mask = perturbation.new_zeros(perturbation.size())
    global_step = 0  # global counter
    

    grad_weights = torch.ones([accumulation_steps]+list(perturbation.size()), requires_grad=True, device=device)
    weight_optimizer = torch.optim.Adam([grad_weights], lr= 1 / opt.inner )
    
    for epoch in range(opt.epochs):
        pbar = enumerate(dataloader)
        pbar = tqdm(pbar, total=len(dataloader))
        for _, (imgs, masks, targets, index) in pbar:  # batch -------------------------------------------------------------
            i = global_step  # use global counter
            global_step += 1  # increment counter
            # continue
            score_loss, _valid_scores_005, _valid_scores_03 = get_loss(model_det, imgs, masks, targets, device, nms_cfg)
            
            # Smooth loss
            _msk_pert = perturbation * mask_image
            smooth_loss = torch.sum(torch.abs(_msk_pert[ :, :-1, :] - _msk_pert[:, 1:, :])) + \
                          torch.sum(torch.abs(_msk_pert[ :-1, : , :] - _msk_pert[ 1:, :, :]))
            smooth_loss = smooth_loss/mask_image.sum()
            # l2 reg term
            l2_loss = torch.nn.functional.mse_loss(perturbation, perturbation.new_zeros(perturbation.size()), reduction='sum')
            l2_loss = l2_loss / mask_image.sum()

            # Combine the losses
            total_loss += score_loss.detach()
            det_bbox_03 += _valid_scores_03
            det_bbox_005 += _valid_scores_005
            
            if score_loss == 0 and i%(200//opt.batch_size) != 0 :
                continue
            
            # score_loss.backward(retain_graph=False) 
            # optim.step()
            optim.zero_grad()
            all_loss = score_loss + opt.l_alpha * l2_loss + opt.l_beta * smooth_loss
            all_loss.backward()
            saved_grads.append(perturbation.grad.detach().clone())  # Save each gradient separately
            indexs.append(index)
            # grad_mask[perturbation.grad != 0] += 1  
            
            if  accumulation_steps == len(indexs):
                # # Accumulate gradients
                stacked_grads = torch.stack(saved_grads)

                for _ in range( opt.inner):
                    # norm_grad_weights = grad_weights / grad_weights.norm(1, dim=0, keepdim=True)
                    weighted_grads = (grad_weights[:len(stacked_grads)] * stacked_grads).sum(dim=0) 
                    
                    # sum_grads = torch.sum(stacked_grads, dim=0)
                    
                    # grad_mask[grad_mask==0] = 1 
                    # perturbation.grad = sum_grads / grad_mask 
                    # perturbation.grad = weighted_grads
                    # perturbation.grad = perturbation.grad / accumulation_steps  # Average the gradient
                    
                    # optim.step()
                    if optim.state_dict()['state'] == {}:
                        m_prev, v_prev, t = 0,0,1
                    else:
                        m_prev = optim.state_dict()['state'][0]['exp_avg']
                        v_prev = optim.state_dict()['state'][0]['exp_avg_sq']
                        t = optim.state_dict()['state'][0]['step'] + 1
                    grad_updated, _, _ =adam_update(weighted_grads, m_prev, v_prev, t, opt.lr  )
                    # Compute temporary perturbation update while keeping graph
                    perturbation_updated = perturbation.detach().clone() - grad_updated
                    perturbation_updated = torch.clamp(UV_optim + perturbation_updated, 0, 1) - UV_optim
                    

                    # pool_perturbation = random_pool(perturbation_updated.permute([2,0,1])[None,:,:,:]).squeeze(1).permute([1,2,0])


                    # Mix the upsampled perturbation with the original UV map
                    UV_optim_in = mix_image(UV_optim + perturbation_updated, mask_image, UV_origin)
                    # textures = LoadTextures.apply(UV_optim_in, faces_3_2, texture_origin, is_update, wrap_way, bilinear_way, device)
                    dataloader.dataset.uv_textures = UV_optim_in.permute([2,0,1])[None,:,:,:]
                    # textures = textures.unsqueeze(0)
                    # dataset.set_textures(textures)

                    _indexs = [item for tuple_item in indexs for item in tuple_item]
                    imgs, masks, targets, _ = dataloader.iterator._dataset_fetcher.fetch(_indexs)
                    weighted_loss, _, _ = get_loss(model_det, imgs, masks, targets, device, nms_cfg, reduction='sum')
                    # weighted_loss += 1e-4 * torch.nn.functional.l1_loss(grad_weights, grad_weights.new_zeros(grad_weights.size()),reduction='sum')
                    print('weighted_loss:', weighted_loss)
                    weighted_loss += l2_1_norm(grad_weights[:len(stacked_grads)])  / grad_weights.numel()
                    weighted_loss.backward()
                    grad_weights.grad =  torch.nan_to_num(grad_weights.grad, nan=0.0)
                    weight_optimizer.step()
                    weight_optimizer.zero_grad()
                    
                    if weighted_loss < 1e-6:
                        break
                    
                # norm_grad_weights = grad_weights.data  / grad_weights.data.norm(1, dim=0, keepdim=True)
                perturbation.grad = (stacked_grads.data * grad_weights.data[:len(stacked_grads)]).sum(0)
                
                # vis_grad(perturbation, imgs, opt.log_root, epoch, i)
                optim.step()
                optim.zero_grad()
                indexs = []
                saved_grads = []  # Clear the saved gradients

                grad_weights.data[:] = 1. 
                weight_optimizer.state.clear()  # Clear the optimizer state
                # sum_grads[:]=0

                
            # UV_optim = UV_optim.detach().clone().clamp(0,1).requires_grad_()
            # optim = torch.optim.Adam([UV_optim], lr=0.01)
            perturbation.data = torch.clamp(UV_optim + perturbation.data, 0, 1) - UV_optim
            
            # ori_pertubation = perturbation.detach().clone()
            # ori_UV_optim_in = mix_image(UV_optim+ori_pertubation, mask_image, UV_origin)

            # perturbation.data = random_pool(perturbation.data.permute([2,0,1])[None,:,:,:]).squeeze(1).permute([1,2,0]).detach()
            
            UV_optim_in = mix_image(UV_optim+perturbation, mask_image, UV_origin)

            if i%(200//opt.batch_size) == 0 and i!=0:
                det_bbox_03 = det_bbox_03 / 200
                det_bbox_005 = det_bbox_005 / 200
                total_loss= total_loss/(200//opt.batch_size)
                scheduler.step(total_loss)
                current_lr = optim.param_groups[0]['lr']
                
                    
                # Inside the training loop
                log_message = f'Iter {i}: avg loss: {total_loss} avg det_03: {det_bbox_03} avg det_005: {det_bbox_005} smooth loss: {smooth_loss} Learning Rate: {current_lr}  accum_step: {accumulation_steps}\n '
                logger.info(log_message)


                    
                total_loss = 0
                det_bbox_03 = 0
                det_bbox_005 = 0
                Image.fromarray((UV_optim_in.squeeze().detach().clone().cpu().numpy()*255).astype(np.uint8)).transpose(Image.FLIP_TOP_BOTTOM).save(os.path.join(opt.log_root, f'{epoch}_{i}.png'))
                

                
            # textures=LoadTextures.apply(UV_optim_in, faces_3_2, texture_origin, is_update,wrap_way,bilinear_way, device)
            dataloader.dataset.uv_textures = UV_optim_in.permute([2,0,1])[None,:,:,:]
            # textures=textures.unsqueeze(0)
            # dataset.set_textures(textures)
            




if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # hyperparameter for training adversarial camouflage
    # ------------------------------------#

    # parser.add_argument('--config', type=str, default='/home/sysu/.code/physical_attack/mmdet_pa/configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py', help='data.yaml path')
    parser.add_argument('--config', type=str, default='../mmdet_pa/configs/yolo/yolov3_d53_8xb8-ms-608-273e_coco.py', help='data.yaml path')
    # parser.add_argument('--checkpoint', type=str, default='/home/sysu/.cache/torch/hub/checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth', help='data.yaml path')
    parser.add_argument('--checkpoint', type=str, default='~/.cache/torch/hub/checkpoints/yolov3_d53_mstrain-608_273e_coco_20210518_115020-a2c3acb8.pth', help='data.yaml path')
    parser.add_argument('--data', type=str, default='configs/carla1.yaml', help='data.yaml path')
    # parser.add_argument('--obj_file', type=str, default='assets/car_asset_E2E/pytorch3d_Etron.obj', help='3d car model obj')
    parser.add_argument('--obj_file', type=str, default='assets/car_etron/test.obj', help='3d car model obj')

    parser.add_argument('--mask_file', type=str, default='assets/car_etron/mask.png', help='UV mask')

    parser.add_argument('--log_root', type=str, default='./logs/exp1') 

    parser.add_argument('--device', default=1, type=int, help='cuda device, i.e. 0 or 0,1,2,3 or cpu')    
    
    # new param
    parser.add_argument('--accum', default=20, type=int, )    
    parser.add_argument('--inner', default=5, type=int, )    
    parser.add_argument('--lr', default=0.1, type=float, )    
    parser.add_argument('--epochs', default=3, type=int, )    
    parser.add_argument('--kernel_size', type=int, default=8)
    parser.add_argument('--l_alpha', type=float, default=0.)
    parser.add_argument('--l_beta', type=float, default=1.)

    #####
    
    parser.add_argument('--hyp', type=str, default='configs/hyp.scratch.yaml', help='hyperparameters path')
    parser.add_argument('--batch-size', type=int, default=1, help='total batch size for all GPUs')
    parser.add_argument('--classes', nargs='+', type=int, default=[2],
                        help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--texturesize', type=int, default=16, help='continue from which epoch')
    opt = parser.parse_args()

    with open(opt.hyp) as f:
        hyp = yaml.safe_load(f)  # load hyps
    device =torch.device('cuda', opt.device)
    
    train(hyp, opt, device)



