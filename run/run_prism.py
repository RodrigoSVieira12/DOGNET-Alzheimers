from __future__ import division
import sys
sys.path.insert(0, r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master")

import numpy as np
import pandas as pd
import dognet
import torch
from torch.autograd import Variable
from skimage.io import imsave
import os

# Modificação 1: Adicionar função para normalizar imagens para salvamento
def normalize_for_saving(img):
    """Normaliza a imagem float para o intervalo [0, 255] para salvamento."""
    # Garantir que os valores estejam no intervalo [0, 1]
    img_norm = np.clip(img, 0, 1)
    # Converter para valores de 0 a 255 (uint8)
    return (img_norm * 255).astype(np.uint8)

# Resto do código permanece igual até onde o erro ocorre

req_channels=[b'synapsin-1', b'PSD-95', b'VGLUT1',b'bassoon']
print(req_channels)
rep21 = dognet.data.Prism(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep2-1\\Rep2-1.npz",req_channels=req_channels)
rep31 = dognet.data.Prism(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep3-1\\Rep3-1.npz",req_channels=req_channels)
rep31_map = dognet.data.Prism(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep3-1\\Rep3-1.npz",req_channels=[b'MAP2'])

# Carregando anotações
rep21_anno = rep21.get_annotations(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep2-1\annotation_data_mbs_final.r2-1.mat") 
rep21_anno += rep21.get_annotations(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep2-1\annotation_data_smg.r2-1.mat")

rep31_anno = rep31.get_annotations(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep3-1\\annotation_data_mbs.r3-1.mat")
rep31_anno += rep31.get_annotations(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\datasets\prism17\rep3-1\\annotation_data_smg.r3-1.mat")

# Funções para normalização e processamento de dados
def get_normparams(data):
    return data.mean(axis=(0,2,3)), data.min(axis=(0,2,3)), data.max(axis=(0,2,3))

def normalize(im, norm_data):
    meanx, minx, maxx = norm_data
    x = np.copy(im.astype(np.float32))
    x = x.transpose(1,2,0)
    x = (x - meanx - minx)/(maxx - minx)
    return x.transpose(2,0,1)

def inference(net, image, get_intermediate=False):
    x = np.expand_dims(image, 0)
    vx = Variable(torch.from_numpy(x).float())
    if torch.cuda.is_available():
        vx = vx.cuda()
    
    res, inter = net(vx)
    if get_intermediate:
        return res.data.cpu().numpy(), inter.data.cpu().numpy()
    return res.data.cpu().numpy()

def estimate(net, test_set):
    mf1 = []
    mprec = []
    mrec = []
    for test in test_set:
        y = inference(net, normalize(test.image, get_normparams(rep21.data)))
        xx, yy, _ = dognet.find_peaks(y[0,0], 3)
        dog_pts = np.array([yy, xx]).transpose(1,0)
        xs, ys = test.x, test.y
        gt_pts = np.array([xs, ys]).transpose(1,0)
        prec = 0
        rec = 0
        f1 = 0 
        if len(xx) > 0:
            prec, rec, f1, _ = dognet.get_metric(gt_pts, dog_pts, s=4.)
        mf1.append(f1)
        mprec.append(prec)
        mrec.append(rec)
    return np.mean(mf1), np.mean(mprec), np.mean(mrec)

# Treinamento
print("Length of rep21_anno:", len(rep21_anno))
if len(rep21_anno) > 0:
    print("Type of first annotation item:", type(rep21_anno[0]))
    if hasattr(rep21_anno[0], 'image'):
        print("Image shape:", rep21_anno[0].image.shape)
    else:
        print("No 'image' attribute in annotation item")
    if hasattr(rep21_anno[0], 'labels'):
        print("Labels shape:", rep21_anno[0].labels.shape)
    else:
        print("No 'labels' attribute in annotation item")

gen = dognet.create_generator([normalize(r.image, get_normparams(rep21.data)) for r in rep21_anno[:2]],
                              [l.labels for l in rep21_anno[:2]])
net = dognet.SimpleIsotropic(len(req_channels), 11, 4, learn_amplitude=True, return_intermediate=True)
net.weights_init()
if torch.cuda.is_available():
    print('with CUDA')
    net = net.cuda()
else:
    print('CUDA is not detected, running on CPU.')
net, errors = dognet.train_routine(net, gen, n_iter=3000, margin=5)
print(estimate(net, rep31_anno))

# Processar e salvar resultados
print("processing PRISM dataset")
# Criar a pasta de resultados se não existir
os.makedirs(r"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\results", exist_ok=True)

for rep, name in zip([rep21, rep31], ['rep21', 'rep31']):
    dm = []
    for fov in range(0, 6):
        x = rep.data[fov]
        y = inference(net, normalize(x, get_normparams(rep21.data)))
        xx, yy, _ = dognet.find_peaks(y[0, 0], 3)
        
        # Modificação 2: Normalizar a imagem de probabilidade para salvamento
        prob_img = normalize_for_saving(y[0, 0])
        imsave(fr"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\results/prism_prob_{name}_{fov}.png", prob_img)
        
        # Preparar a imagem RGB para visualização
        if x.shape[0] >= 3:
            # Usar os primeiros 3 canais para RGB
            pic = x[:3].transpose(1, 2, 0)
            # Normalizar cada canal para o intervalo [0, 255]
            pic_max = np.max(pic, axis=(0, 1))
            pic_min = np.min(pic, axis=(0, 1))
            pic_norm = np.zeros_like(pic)
            for c in range(3):
                if pic_max[c] > pic_min[c]:
                    pic_norm[:, :, c] = (pic[:, :, c] - pic_min[c]) / (pic_max[c] - pic_min[c]) * 255
            
            pic_norm = pic_norm.astype(np.uint8)
            
            # Adicionar marcações
            for x_pos, y_pos in zip(xx, yy):
                x_pos, y_pos = int(x_pos), int(y_pos)
                if 0 <= x_pos < pic_norm.shape[0] and 0 <= y_pos < pic_norm.shape[1]:
                    # Marcar em vermelho
                    for i in range(max(0, x_pos-1), min(pic_norm.shape[0], x_pos+2)):
                        if 0 <= y_pos < pic_norm.shape[1]:
                            pic_norm[i, y_pos, 0] = 255
                            pic_norm[i, y_pos, 1] = 0
                            pic_norm[i, y_pos, 2] = 0
                    
                    for j in range(max(0, y_pos-1), min(pic_norm.shape[1], y_pos+2)):
                        if 0 <= x_pos < pic_norm.shape[0]:
                            pic_norm[x_pos, j, 0] = 255
                            pic_norm[x_pos, j, 1] = 0
                            pic_norm[x_pos, j, 2] = 0
            
            imsave(fr"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\results/prism_loc_{name}_{fov}.png", pic_norm)
        
        # Extrair descritores
        for c in range(len(req_channels)):
            if len(xx) > 0:  # Verificar se há pontos detectados
                desc = dognet.extract_descriptor(x[c], xx, yy, 5)
                dm += [[fov, req_channels[c]] + d for d in desc]
    
    if dm:  # Verificar se há dados de descriptor
        dm = np.array(dm)
        d = {
            'fov': dm[:, 0],
            'marker': dm[:, 1],
            'x': dm[:, 2],
            'y': dm[:, 3],
            'A': dm[:, 4],
            'L1': dm[:, 5],
            'L2': dm[:, 6],
            'sigmax2': dm[:, 7],
            'sigmay2': dm[:, 8],
            'sigmaxy': dm[:, 9],
            'angle': dm[:, 10],
            'x_dog': dm[:, 11],
            'y_dog': dm[:, 12]
        }
        df = pd.DataFrame(data=d)
        df.to_csv(fr"C:\Users\leono\OneDrive\Ambiente de Trabalho\universidade\3º ano\PIC\dognet-master\results/prism17_{name}.csv")