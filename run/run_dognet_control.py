from __future__ import division
import sys
import os
import glob
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


sys.path.insert(0, r'C:\Users\Lenovo\Desktop\DeepPredict\dognet-master')

from scipy.ndimage import gaussian_filter
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from skimage.io import imread, imsave
from skimage.measure import label, regionprops
from matplotlib_scalebar.scalebar import ScaleBar
from skimage.transform import rescale
import dognet
from dognet.networks import DeepNetwork
import pandas as pd
from torch.autograd import Variable
from skimage.draw import disk
from scipy import ndimage
from skimage.feature import peak_local_max as peak_local_maxima


# ==============================================
# ARQUITETURA DA REDE MELHORADA
# ==============================================
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoG2DIsotropic(nn.Module):
    def __init__(self, filter_size, in_channels, n_gaussian, learn_amplitude=False):
        super(DoG2DIsotropic, self).__init__()
        # Aqui vamos criar 2 grupos de filtros Gaussianos isotrópicos para DoG:
        # Cada filtro deve ter shape [out_channels, in_channels/groups, H, W]
        # Vamos gerar filtros depthwise, ou seja, grupos = in_channels
        # O número de filtros de saída será in_channels * n_gaussian
        # Então out_channels = in_channels * n_gaussian

        self.in_channels = in_channels
        self.n_gaussian = n_gaussian
        self.filter_size = filter_size

        # Instanciando os filtros Gaussianos isotrópicos - precisa implementar ou usar dognet.Gaussian2DIsotropic
        # Aqui vou simular com parâmetros treináveis para exemplo:
        # Para cada canal de entrada, terá n_gaussian filtros (amplitude, sigma, etc.)
        # Como dognet não está definido, vamos criar parâmetros aleatórios simulando filtros.

        # Para simplificar, vou criar filtros fixos aleatórios (exemplo)
        self.weight_A = nn.Parameter(torch.randn(in_channels * n_gaussian, 1, filter_size, filter_size))
        self.weight_B = nn.Parameter(torch.randn(in_channels * n_gaussian, 1, filter_size, filter_size))

        self.padding = filter_size // 2  # manter tamanho com padding 'same'

    def forward(self, x):
        # x tem shape [batch, in_channels, H, W]
        # Queremos aplicar conv2d com filtros de shape [out_channels, 1, Hf, Wf]
        # Em grupos=in_channels, com out_channels = in_channels * n_gaussian

        # Como os pesos estão em shape [in_channels * n_gaussian, 1, Hf, Wf], e groups=in_channels,
        # temos n_gaussian filtros por canal, como esperado.

        filters = self.weight_A - self.weight_B  # shape [in_channels*n_gaussian,1,Hf,Wf]

        # Aplicar conv2d agrupado (depthwise com multiplicidade n_gaussian)
        out = F.conv2d(x, filters, padding=self.padding, groups=self.in_channels)

        return out  # shape [batch, in_channels*n_gaussian, H, W]



class DeepIsotropicImproved(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, filter_size=9, k=4, n_layers=2, learn_amplitude=False):
        super(DeepIsotropicImproved, self).__init__()

        # Definindo os canais intermediários conforme multiplicadores:
        c1 = in_channels * k         # 3*4=12
        c2 = c1 * k                 # 12*4=48
        c3 = c2 * k                 # 48*4=192
        c4 = c3 * k                 # 192*4=768

        # Encoder 1
        self.encoder1 = nn.Sequential(
            DoG2DIsotropic(filter_size, in_channels, k, learn_amplitude),  # entrada: 3, saída: 12 canais
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            DoG2DIsotropic(filter_size, c1, k, learn_amplitude),           # entrada: 12, saída: 48 canais
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)
        )

        # Encoder 2
        self.encoder2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoG2DIsotropic(filter_size, c2, k, learn_amplitude),           # entrada: 48, saída: 192 canais
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            DoG2DIsotropic(filter_size, c3, k, learn_amplitude),           # entrada: 192, saída: 768 canais
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True)
        )

        # Decoder 1
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(c4, c2, kernel_size=2, stride=2),          # de 768 para 48 canais
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)
        )

        # Decoder 2
        self.decoder2 = nn.Sequential(
            DoG2DIsotropic(filter_size, c2 * 2, k, learn_amplitude),       # entrada: 48+48=96, saída: 96*4=384 canais
            nn.BatchNorm2d((c2 * 2) * k),
            nn.ReLU(inplace=True),
            DoG2DIsotropic(filter_size, (c2 * 2) * k, k, learn_amplitude), # entrada: 384, saída: 384*4=1536 canais
            nn.BatchNorm2d(((c2 * 2) * k) * k),
            nn.ReLU(inplace=True),
            nn.Conv2d(((c2 * 2) * k) * k, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        enc1 = self.encoder1(x)      # shape: batch x c2 x H x W
        enc2 = self.encoder2(enc1)   # shape: batch x c4 x H/2 x W/2 (devido maxpool)

        dec1 = self.decoder1(enc2)   # shape: batch x c2 x H x W (upsampled)

        # Concatenar dec1 com enc1 no eixo canais
        dec2_input = torch.cat([dec1, enc1], dim=1)  # shape: batch x (c2*2) x H x W

        dec2 = self.decoder2(dec2_input)  # saída: batch x out_channels x H x W

        return dec2


# ==============================================
# FUNÇÕES AUXILIARES MELHORADAS
# ==============================================
def analyze_image_dimensions(images_dir, image_extensions=['.tif', '.tiff', '.png', '.jpg']):
    """Analyze all images in directory to understand their dimensions"""
    image_info = []
    print("=== ANÁLISE DE DIMENSÕES DAS IMAGENS ===\n")
    
    for ext in image_extensions:
        for img_path in glob.glob(os.path.join(images_dir, f'*{ext}')):
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            
            try:
                img = imread(img_path)
                info = {
                    'name': img_name,
                    'path': img_path,
                    'original_shape': img.shape,
                    'dtype': str(img.dtype),
                    'min_val': img.min(),
                    'max_val': img.max(),
                    'size_mb': os.path.getsize(img_path) / (1024*1024)
                }
                
                if len(img.shape) == 3:
                    if img.shape[2] <= 4:
                        info['format'] = 'HWC'
                        info['channels'] = img.shape[2]
                        info['height'] = img.shape[0]
                        info['width'] = img.shape[1]
                    else:
                        info['format'] = 'CHW'
                        info['channels'] = img.shape[0]
                        info['height'] = img.shape[1]
                        info['width'] = img.shape[2]
                elif len(img.shape) == 2:
                    info['format'] = 'HW'
                    info['channels'] = 1
                    info['height'] = img.shape[0]
                    info['width'] = img.shape[1]
                else:
                    info['format'] = 'UNKNOWN'
                
                image_info.append(info)
                print(f"📷 {img_name}")
                print(f"   Shape: {img.shape} [{info['format']}]")
                print(f"   Size: {info['height']}x{info['width']} pixels, {info['channels']} channels")
                print(f"   Type: {img.dtype}, Range: [{img.min():.2f}, {img.max():.2f}]")
                print(f"   File: {info['size_mb']:.2f} MB\n")
                
            except Exception as e:
                print(f"❌ Error loading {img_path}: {e}")
    
    return image_info

def recommend_patch_size(image_info):
    """Recommend optimal patch size based on image dimensions"""
    if not image_info:
        return 128, 128  # Aumentado o patch size padrão
    
    min_height = min([info['height'] for info in image_info if info['height'] > 0])
    min_width = min([info['width'] for info in image_info if info['width'] > 0])
    
    print("=== ANÁLISE DE TAMANHOS RECOMENDADOS ===\n")
    print(f"Dimensões mínimas encontradas: {min_height}x{min_width}")
    
    recommended_patch = min(min_height, min_width) // 3  # Menos agressivo
    common_sizes = [64, 128, 256, 512]
    best_size = max([s for s in common_sizes if s <= recommended_patch], default=64)
    
    print(f"Tamanho de patch recomendado: {best_size}x{best_size}\n")
    return best_size, best_size

def load_lab_annotations(csv_path):
    """
    Load annotations from laboratory CSV file, correctly handling colocalized synapses.
    Each synapse has two entries (channel 1 and channel 2), so we need to:
    1. Group coordinates by pairs
    2. Calculate average coordinates for each synapse
    3. Count each pair as one synapse
    """
    df = pd.read_csv(csv_path)
    annotations = {}
    
    print("=== ANÁLISE DO CSV DE ANOTAÇÕES ===")
    print(f"Total de linhas no CSV: {len(df)}")
    
    # Agrupar por imagem primeiro
    image_groups = {}
    
    for _, row in df.iterrows():
        source_name = row['Source.Name']
        image_name = os.path.splitext(source_name.replace('_Results.csv', ''))[0]
        if image_name.endswith('_oneZ'):
            image_name = image_name[:-5]
            
        x_coord = row['X_(px)']
        y_coord = row['Y_(px)']
        
        # Assumindo que existe uma coluna que identifica o canal, ou podemos usar a ordem
        # Vamos agrupar coordenadas muito próximas (mesmo ponto, canais diferentes)
        
        if image_name not in image_groups:
            image_groups[image_name] = []
        
        image_groups[image_name].append((x_coord, y_coord))
    
    print(f"Imagens encontradas: {len(image_groups)}")
    
    # Processar cada imagem para encontrar pares de coordenadas
    for image_name, coords_list in image_groups.items():
        print(f"\n📷 Processando {image_name}:")
        print(f"   Total de coordenadas brutas: {len(coords_list)}")
        
        # Agrupar coordenadas muito próximas (tolerância de 2 pixels)
        synapse_coords = []
        used_indices = set()
        tolerance = 8.0  # pixels
        
        for i, (x1, y1) in enumerate(coords_list):
            if i in used_indices:
                continue
                
            # Procurar coordenada par (muito próxima)
            pair_found = False
            for j, (x2, y2) in enumerate(coords_list):
                if j <= i or j in used_indices:
                    continue
                    
                # Calcular distância euclidiana
                distance = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                
                if distance <= tolerance:
                    # Encontrou par - calcular coordenada média
                    avg_x = (x1 + x2) / 2.0
                    avg_y = (y1 + y2) / 2.0
                    synapse_coords.append((avg_x, avg_y))
                    
                    used_indices.add(i)
                    used_indices.add(j)
                    pair_found = True
                    
                    print(f"   Par encontrado: ({x1:.1f},{y1:.1f}) + ({x2:.1f},{y2:.1f}) → ({avg_x:.1f},{avg_y:.1f})")
                    break
            
            # Se não encontrou par, pode ser coordenada isolada (erro nos dados)
            if not pair_found:
                print(f"   ⚠  Coordenada sem par: ({x1:.1f},{y1:.1f}) - adicionando como sinapse única")
                synapse_coords.append((x1, y1))
                used_indices.add(i)
        
        annotations[image_name] = synapse_coords
        print(f"   ✅ Sinapses finais: {len(synapse_coords)} (de {len(coords_list)} coordenadas brutas)")
        
        # Verificação de consistência
        expected_synapses = len(coords_list) // 2
        if len(synapse_coords) != expected_synapses:
            print(f"   ⚠  ATENÇÃO: Esperado {expected_synapses} sinapses, obtido {len(synapse_coords)}")
    
    return annotations

def load_lab_annotations_alternative(csv_path):
    """
    Versão alternativa que assume ordem sequencial dos canais no CSV
    (primeira linha = canal 1, segunda linha = canal 2, etc.)
    """
    df = pd.read_csv(csv_path)
    annotations = {}
    
    print("=== ANÁLISE DO CSV DE ANOTAÇÕES (VERSÃO ALTERNATIVA) ===")
    print(f"Total de linhas no CSV: {len(df)}")
    
    # Agrupar por imagem
    image_groups = {}
    
    for _, row in df.iterrows():
        source_name = row['Source.Name']
        image_name = os.path.splitext(source_name.replace('_Results.csv', ''))[0]
        if image_name.endswith('_oneZ'):
            image_name = image_name[:-5]
            
        x_coord = row['X_(px)']
        y_coord = row['Y_(px)']
        
        if image_name not in image_groups:
            image_groups[image_name] = []
        
        image_groups[image_name].append((x_coord, y_coord))
    
    # Processar assumindo que coordenadas vêm em pares sequenciais
    for image_name, coords_list in image_groups.items():
        print(f"\n📷 Processando {image_name}:")
        print(f"   Total de coordenadas: {len(coords_list)}")
        
        synapse_coords = []
        
        # Processar em pares (assumindo ordem sequencial)
        for i in range(0, len(coords_list), 2):
            if i + 1 < len(coords_list):
                x1, y1 = coords_list[i]
                x2, y2 = coords_list[i + 1]
                
                # Coordenada média
                avg_x = (x1 + x2) / 2.0
                avg_y = (y1 + y2) / 2.0
                synapse_coords.append((avg_x, avg_y))
                
                distance = np.sqrt((x1 - x2)*2 + (y1 - y2)*2)
                print(f"   Par {i//2 + 1}: ({x1:.1f},{y1:.1f}) + ({x2:.1f},{y2:.1f}) → ({avg_x:.1f},{avg_y:.1f}) [dist: {distance:.1f}]")
            else:
                # Número ímpar de coordenadas - última fica sozinha
                x1, y1 = coords_list[i]
                synapse_coords.append((x1, y1))
                print(f"   Coordenada isolada: ({x1:.1f},{y1:.1f})")
        
        annotations[image_name] = synapse_coords
        print(f"   ✅ Sinapses finais: {len(synapse_coords)}")
    
    return annotations

# Função para testar e comparar os dois métodos
def test_annotation_methods(csv_path):
    """Testa ambos os métodos de carregamento e compara resultados"""
    print("🔍 TESTANDO MÉTODOS DE CARREGAMENTO DE ANOTAÇÕES\n")
    
    print("MÉTODO 1: Agrupamento por proximidade")
    annotations1 = load_lab_annotations(csv_path)
    
    print("\n" + "="*60)
    print("MÉTODO 2: Ordem sequencial")
    annotations2 = load_lab_annotations_alternative(csv_path)
    
    print("\n" + "="*60)
    print("🔍 COMPARAÇÃO DOS RESULTADOS:")
    
    for image_name in set(list(annotations1.keys()) + list(annotations2.keys())):
        count1 = len(annotations1.get(image_name, []))
        count2 = len(annotations2.get(image_name, []))
        
        status = "✅" if count1 == count2 else "⚠"
        print(f"{status} {image_name}: Método1={count1}, Método2={count2}")
        
        if count1 != count2:
            print(f"   DIFERENÇA DETECTADA!")
    
    total1 = sum(len(coords) for coords in annotations1.values())
    total2 = sum(len(coords) for coords in annotations2.values())
    
    print(f"\n📊 TOTAIS:")
    print(f"   Método 1 (proximidade): {total1} sinapses")
    print(f"   Método 2 (sequencial): {total2} sinapses")
    
    return annotations1, annotations2

# Para usar no código principal, substitua a linha:
# annotations = load_lab_annotations(CSV_PATH)
# 
# Por:
# annotations1, annotations2 = test_annotation_methods(CSV_PATH)
# annotations = annotations1  # ou annotations2, dependendo de qual funciona melhor

def load_and_standardize_images_rgb(images_dir, target_channels=3, image_extensions=['.tif', '.tiff', '.png', '.jpg']):
    """Load and standardize all images to RGB (3 channels) with better normalization"""
    images = {}
    print("=== CARREGAMENTO E PADRONIZAÇÃO (RGB) ===\n")
    
    for ext in image_extensions:
        for img_path in glob.glob(os.path.join(images_dir, f'*{ext}')):
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            if img_name.endswith('_oneZ'):
                img_name = img_name[:-5]
            
            try:
                img = imread(img_path)
                
                # Normalização melhorada
                if img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                elif img.dtype == np.uint16:
                    # Normalização adaptativa baseada no percentil
                    p99 = np.percentile(img, 99)
                    img = np.clip(img.astype(np.float32) / p99, 0, 1)
                else:
                    img = img.astype(np.float32)
                    if img.max() > 1:
                        img = img / img.max()
                
                # Conversão para RGB
                if len(img.shape) == 2:
                    img = np.stack([img]*3, axis=-1)
                elif len(img.shape) == 3:
                    if img.shape[2] == 1:
                        img = np.repeat(img, 3, axis=2)
                    elif img.shape[2] == 4:
                        img = img[:, :, :3]
                    elif img.shape[2] > 4:
                        img = img[:, :, :3]
                
                img = img.transpose(2, 0, 1)  # (H,W,C) -> (C,H,W)
                images[img_name] = img
                print(f"✅ {img_name}: {img.shape} [RGB standardized]")
                
            except Exception as e:
                print(f"❌ Error loading {img_path}: {e}")
    
    print(f"\nCarregadas {len(images)} imagens em RGB.")
    return images

def make_labels_from_coords(img_shape, coords, radius=8):
    """Create binary labels from coordinate list with smaller radius"""
    labels = np.zeros(img_shape[-2:])
    for x, y in coords:
        x, y = int(round(x)), int(round(y))
        if 0 <= y < labels.shape[0] and 0 <= x < labels.shape[1]:
            rr, cc = disk((y, x), radius, shape=labels.shape)
            labels[rr, cc] = 1
    return labels

def create_balanced_generator_rgb(images, labels, patch_size, positive_ratio=0.3):
    """Create balanced generator that ensures positive samples"""
    valid_indices = []
    positive_coords = []  # Store coordinates of positive regions
    
    for i, (img, label) in enumerate(zip(images, labels)):
        if img.shape[1] >= patch_size[0] and img.shape[2] >= patch_size[1]:
            valid_indices.append(i)
            # Find positive regions
            pos_y, pos_x = np.where(label > 0)
            if len(pos_y) > 0:
                positive_coords.append(list(zip(pos_y, pos_x)))
            else:
                positive_coords.append([])
        else:
            print(f"⚠  Imagem {i} muito pequena ({img.shape[1]}x{img.shape[2]}), ignorada.")
    
    if not valid_indices:
        raise ValueError("Nenhuma imagem é grande o suficiente para o patch size!")
    
    print(f"✅ {len(valid_indices)} de {len(images)} imagens serão usadas.")
    
    def generator():
        while True:
            idx = np.random.choice(valid_indices)
            img = images[idx]
            label = labels[idx]
            
            max_y = img.shape[1] - patch_size[0] 
            max_x = img.shape[2] - patch_size[1]
            
            # Decidir se gerar patch positivo ou negativo
            if np.random.random() < positive_ratio and len(positive_coords[idx]) > 0:
                # Gerar patch com sinapses
                pos_y, pos_x = positive_coords[idx][np.random.randint(len(positive_coords[idx]))]
                # Centralizar patch na região positiva
                y = max(0, min(max_y, pos_y - patch_size[0]//2))
                x = max(0, min(max_x, pos_x - patch_size[1]//2))
            else:
                # Gerar patch aleatório
                y = np.random.randint(0, max_y + 1)
                x = np.random.randint(0, max_x + 1)
            
            img_patch = img[:, y:y+patch_size[0], x:x+patch_size[1]]
            label_patch = label[y:y+patch_size[0], x:x+patch_size[1]]
            
            return (np.expand_dims(img_patch, 0), 
                    np.expand_dims(np.expand_dims(label_patch, 0), 0))
    
    return generator

def count_synapses_from_probability_map(prob_map, min_distance=15, threshold=0.3):
    """Count individual synapses from probability map using peak detection"""
    # Aplicar threshold
    binary = prob_map > threshold
    
    if not np.any(binary):
        return 0, [], binary
    
    # Encontrar picos locais (máximos locais)
    coordinates = peak_local_maxima(prob_map, min_distance=min_distance, threshold_abs=threshold)
    
    # Filtrar picos fracos
    valid_peaks = []
    for i in range(len(coordinates)):
        # Extrair coordenadas individuais
        y_coord = coordinates[i][0]  # primeira dimensão
        x_coord = coordinates[i][1]  # segunda dimensão
        coord_tuple = (y_coord, x_coord)
        
        # Verificar se o valor no pico é maior que o threshold
        if prob_map[y_coord, x_coord] > threshold:
            valid_peaks.append(coord_tuple)
    
    return len(valid_peaks), valid_peaks, binary

def inference_with_synapse_counting(net, image, patch_size=256, overlap=64, threshold=0.3):
    """Run inference with sliding window and count synapses"""
    if len(image.shape) == 3 and image.shape[0] != 3:
        if image.shape[2] == 3:
            image = image.transpose(2, 0, 1)
    
    h, w = image.shape[1], image.shape[2]
    prob_map = np.zeros((h, w))
    count_map = np.zeros((h, w))
    
    # Sliding window
    step = patch_size - overlap
    for y in range(0, h - patch_size + 1, step):
        for x in range(0, w - patch_size + 1, step):
            patch = image[:, y:y+patch_size, x:x+patch_size]
            
            # Inference
            patch_tensor = torch.from_numpy(np.expand_dims(patch, 0)).float()
            if torch.cuda.is_available():
                patch_tensor = patch_tensor.cuda()
            
            with torch.no_grad():
                output = net(patch_tensor)
                patch_prob = output[0,0].cpu().numpy()
            
            # Accumulate
            prob_map[y:y+patch_size, x:x+patch_size] += patch_prob
            count_map[y:y+patch_size, x:x+patch_size] += 1
    
    # Average overlapping regions
    prob_map = prob_map / np.maximum(count_map, 1)
    
    # Count synapses
    n_synapses, synapse_coords, binary_mask = count_synapses_from_probability_map(
        prob_map, min_distance=15, threshold=threshold
    )
    
    return prob_map, binary_mask, n_synapses, synapse_coords

# ==============================================
# NOVA FUNÇÃO PARA COMPARAÇÃO VISUAL
# ==============================================
def create_ground_truth_vs_detection_comparison(img, gt_coords, detected_coords, img_name, output_dir):
    """
    Cria uma visualização comparativa entre ground truth e detecções
    
    Args:
        img: imagem original (formato CHW)
        gt_coords: coordenadas do ground truth [(x, y), ...]
        detected_coords: coordenadas detectadas [(y, x), ...]
        img_name: nome da imagem
        output_dir: diretório de saída
    """
    # Converter imagem para HWC para visualização
    if len(img.shape) == 3 and img.shape[0] == 3:
        img_display = img.transpose(1, 2, 0)
    else:
        img_display = img
    
    # Criar figura com 4 subplots
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    
    # 1. Ground Truth
    axes[0].imshow(img_display)
    if gt_coords:
        gt_x, gt_y = zip(*gt_coords)
        axes[0].scatter(gt_x, gt_y, c='lime', s=80, alpha=0.8, marker='o', 
                       edgecolors='darkgreen', linewidths=2, label=f'GT: {len(gt_coords)}')
    axes[0].set_title(f'Ground Truth\nSinapses: {len(gt_coords)}', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    axes[0].legend(loc='upper right')
    
    # 2. Detecções
    axes[1].imshow(img_display)
    if detected_coords:
        det_y, det_x = zip(*detected_coords)  # Nota: coordenadas detectadas estão em (y,x)
        axes[1].scatter(det_x, det_y, c='magenta', s=70, alpha=0.9, marker='x', 
                       linewidths=3, label=f'Det: {len(detected_coords)}')
    axes[1].set_title(f'Detecções\nSinapses: {len(detected_coords)}', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    axes[1].legend(loc='upper right')
    
    # 3. Sobreposição
    axes[2].imshow(img_display)
    if gt_coords:
        gt_x, gt_y = zip(*gt_coords)
        axes[2].scatter(gt_x, gt_y, c='lime', s=100, alpha=0.7, marker='o', 
                       edgecolors='darkgreen', linewidths=2, label=f'GT: {len(gt_coords)}')
    if detected_coords:
        det_y, det_x = zip(*detected_coords)
        axes[2].scatter(det_x, det_y, c='magenta', s=80, alpha=0.8, marker='x', 
                       linewidths=3, label=f'Det: {len(detected_coords)}')
    
    # Calcular métricas simples
    precision, recall, f1 = calculate_detection_metrics(gt_coords, detected_coords, tolerance=15)
    
    axes[2].set_title(f'Sobreposição\nPrec: {precision:.2f}, Rec: {recall:.2f}, F1: {f1:.2f}', 
                     fontsize=12, fontweight='bold')
    axes[2].axis('off')
    axes[2].legend(loc='upper right')
    
    # 4. Mapa de correspondências
    axes[3].imshow(img_display)
    
    # Encontrar correspondências
    matches, unmatched_gt, unmatched_det = find_matches(gt_coords, detected_coords, tolerance=15)
    
    # Desenhar correspondências
    for (gt_idx, det_idx) in matches:
        gt_x, gt_y = gt_coords[gt_idx]
        det_y, det_x = detected_coords[det_idx]
        # Linha conectando GT e detecção
        axes[3].plot([gt_x, det_x], [gt_y, det_y], 'yellow', alpha=0.6, linewidth=2)
        # Pontos matched
        axes[3].scatter(gt_x, gt_y, c='lime', s=100, marker='o', edgecolors='darkgreen', linewidths=2)
        axes[3].scatter(det_x, det_y, c='magenta', s=80, marker='x', linewidths=3)
    
    # GT não correspondido (False Negatives)
    for gt_idx in unmatched_gt:
        gt_x, gt_y = gt_coords[gt_idx]
        axes[3].scatter(gt_x, gt_y, c='red', s=120, marker='o', edgecolors='darkred', 
                       linewidths=3, alpha=0.8)
    
    # Detecções não correspondidas (False Positives)
    for det_idx in unmatched_det:
        det_y, det_x = detected_coords[det_idx]
        axes[3].scatter(det_x, det_y, c='orange', s=100, marker='x', 
                       linewidths=4, alpha=0.8)
    
    axes[3].set_title(f'Correspondências\nTP: {len(matches)}, FN: {len(unmatched_gt)}, FP: {len(unmatched_det)}', 
                     fontsize=12, fontweight='bold')
    axes[3].axis('off')
    
    # Legenda personalizada para o último subplot
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='lime', 
               markeredgecolor='darkgreen', markersize=10, label='GT Matched'),
        Line2D([0], [0], marker='x', color='magenta', markersize=10, 
               markeredgewidth=3, label='Det Matched', linestyle='None'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
               markeredgecolor='darkred', markersize=12, label='False Negative'),
        Line2D([0], [0], marker='x', color='orange', markersize=12, 
               markeredgewidth=4, label='False Positive', linestyle='None')
    ]
    axes[3].legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.suptitle(f'Comparação Ground Truth vs Detecções - {img_name}', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Salvar
    comparison_path = os.path.join(output_dir, f"{img_name}_comparison_detailed.png")
    plt.savefig(comparison_path, dpi=200, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"   💾 Comparação detalhada salva: {comparison_path}")
    
    return precision, recall, f1, len(matches), len(unmatched_gt), len(unmatched_det)

def calculate_detection_metrics(gt_coords, detected_coords, tolerance=15):
    """
    Calcula métricas de detecção com base na distância
    
    Args:
        gt_coords: lista de coordenadas ground truth [(x, y), ...]
        detected_coords: lista de coordenadas detectadas [(y, x), ...]
        tolerance: distância máxima para considerar uma correspondência
    
    Returns:
        precision, recall, f1
    """
    if not gt_coords and not detected_coords:
        return 1.0, 1.0, 1.0
    if not gt_coords:
        return 0.0, 1.0, 0.0  # Sem GT, mas há detecções
    if not detected_coords:
        return 1.0, 0.0, 0.0  # Há GT, mas sem detecções
    
    matches, unmatched_gt, unmatched_det = find_matches(gt_coords, detected_coords, tolerance)
    
    tp = len(matches)
    fp = len(unmatched_det)
    fn = len(unmatched_gt)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1

def find_matches(gt_coords, detected_coords, tolerance=15):
    """
    Encontra correspondências entre GT e detecções baseado na distância
    
    Returns:
        matches: lista de tuplas (gt_idx, det_idx)
        unmatched_gt: lista de índices GT não correspondidos
        unmatched_det: lista de índices detecções não correspondidas
    """
    if not gt_coords or not detected_coords:
        return [], list(range(len(gt_coords))), list(range(len(detected_coords)))
    
    # Converter coordenadas para arrays numpy
    gt_array = np.array(gt_coords)  # (x, y)
    det_array = np.array([(x, y) for (y, x) in detected_coords])  # converter (y,x) para (x,y)
    
    # Calcular matriz de distâncias
    from scipy.spatial.distance import cdist
    distances = cdist(gt_array, det_array, metric='euclidean')
    
    matches = []
    used_gt = set()
    used_det = set()
    
    # Encontrar correspondências usando algoritmo guloso (greedy matching)
    while True:
        # Encontrar a menor distância não usada
        min_dist = np.inf
        best_match = None
        
        for i in range(len(gt_coords)):
            if i in used_gt:
                continue
            for j in range(len(detected_coords)):
                if j in used_det:
                    continue
                if distances[i, j] < min_dist and distances[i, j] <= tolerance:
                    min_dist = distances[i, j]
                    best_match = (i, j)
        
        if best_match is None:
            break
            
        matches.append(best_match)
        used_gt.add(best_match[0])
        used_det.add(best_match[1])
    
    unmatched_gt = [i for i in range(len(gt_coords)) if i not in used_gt]
    unmatched_det = [j for j in range(len(detected_coords)) if j not in used_det]
    
    return matches, unmatched_gt, unmatched_det

# ==============================================
# FUNÇÃO DE TREINAMENTO MELHORADA
# ==============================================
def train_model_improved(net, generator, n_iterations=4000):
    """Train model with improved loss and learning rate scheduling"""
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0005, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5000, gamma=0.5)
    
    # Loss com peso para classe positiva
    pos_weight = torch.tensor([3.0])  # Dar mais peso às sinapses
    if torch.cuda.is_available():
        pos_weight = pos_weight.cuda()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Modificar rede para não usar sigmoid (será aplicado no loss)
    net.decoder2[-1] = nn.Identity()  # Remove sigmoid
    
    print(f"📈 Iniciando treino melhorado com {n_iterations} iterações...")
    
    running_loss = 0.0
    for iteration in range(n_iterations):
        # Gerar batch
        img_batch, label_batch = generator()
        
        # Converter para tensores
        img_tensor = torch.from_numpy(img_batch).float()
        label_tensor = torch.from_numpy(label_batch).float()
        
        if torch.cuda.is_available():
            img_tensor = img_tensor.cuda()
            label_tensor = label_tensor.cuda()
        
        # Forward pass
        optimizer.zero_grad()
        output = net(img_tensor)
        
        # Calcular perda
        loss = criterion(output, label_tensor)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        running_loss += loss.item()
        
        # Log melhorado
        if iteration % 500 == 0:
            avg_loss = running_loss / max(1, iteration)
            print(f"Iteração {iteration}/{n_iterations}")
            print(f"   Loss atual: {loss.item():.4f} | Loss média: {avg_loss:.4f}")
            print(f"   Learning rate: {scheduler.get_last_lr()[0]:.6f}")
            print(f"   Label positivos: {label_tensor.sum().item():.0f}")
            
            # Aplicar sigmoid para visualização
            with torch.no_grad():
                output_prob = torch.sigmoid(output)
                print(f"   Output range: [{output_prob.min().item():.4f}, {output_prob.max().item():.4f}]")
    
    # Restaurar sigmoid para inferência
    net.decoder2[-1] = nn.Sigmoid()
    return net
# ==============================================
# CONFIGURAÇÕES PRINCIPAIS
# ==============================================
CSV_PATH = r"C:\Users\Lenovo\Desktop\DeepPredict\dognet-master\datasets\labtrain\manual_annotations_ctrl.csv"
# CSV_PATH = r"C:\Users\User\Desktop\I∫T\6º Semestre\PIC\csv\manual_annotations_kr.csv"
IMAGES_DIR = r"C:\Users\Lenovo\Desktop\DeepPredict\dognet-master\datasets\labtrain\images\Ctrl_One_Z_slice - 2"
# IMAGES_DIR = r"C:\Users\User\Desktop\I∫T\6º Semestre\PIC\Imagens_teste\kr"
#OUTPUT_DIR = r"C:\Users\Lenovo\Desktop\DeepPredict\dognet-master\results\lab_fine_tuned_rgb_improved_marques"
OUTPUT_DIR = r"C:\Users\Lenovo\Desktop\DeepPredict\dognet-master\results\marques_092"
# Caminho das imagens de teste (substituir depois pelo caminho real)
TEST_CSV_PATH = r"C:\Users\Lenovo\Desktop\DeepPredict\dognet-master\datasets\labtrain\manual_annotations_ctrl.csv"
TEST_IMAGES_DIR = r"C:\Users\Lenovo\Desktop\DeepPredict\dognet-master\datasets\labtrain\images\small crops one slice"


os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================
# PIPELINE PRINCIPAL MELHORADO
# ==============================================
try:
    # 1. Análise das imagens
    print("PASSO 1: Analisando dimensões das imagens...")
    image_info = analyze_image_dimensions(IMAGES_DIR)
    patch_height, patch_width = recommend_patch_size(image_info)

    # 2. Carregar anotações
    print("\nPASSO 2: Carregando anotações...")
    annotations = load_lab_annotations(CSV_PATH)
    print(f"✅ Carregadas anotações para {len(annotations)} imagens")
    
    # Estatísticas das anotações
    total_synapses = sum(len(coords) for coords in annotations.values())
    print(f"📊 Total de sinapses anotadas: {total_synapses}")

    # 3. Carregar imagens
    print("\nPASSO 3: Carregando imagens...")
    images = load_and_standardize_images_rgb(IMAGES_DIR)

    # 4. Preparar dados de treino
    print("\nPASSO 4: Preparando dados de treino...")
    train_images = []
    train_labels = []
    
    for img_name, coords in annotations.items():
        if img_name in images:
            img = images[img_name]
            labels = make_labels_from_coords(img.shape, coords, radius=8)
            
            train_images.append(img)
            train_labels.append(labels)
            print(f"✅ {img_name}: {len(coords)} sinapses → {np.sum(labels)} pixels positivos")
        else:
            print(f"⚠  {img_name}: imagem não encontrada")

    # 5. Criar gerador balanceado
    print("\nPASSO 5: Criando gerador balanceado...")
    generator = create_balanced_generator_rgb(train_images, train_labels, (patch_height, patch_width))

    # 6. Inicializar rede melhorada
    print("\nPASSO 6: Inicializando rede melhorada...")
    net = DeepIsotropicImproved(3, 1)
    if torch.cuda.is_available():
        net = net.cuda()
        print("🚀 Treinando com CUDA")
    else:
        print("💻 Treinando com CPU")

    # 7. Treinar com método melhorado
    print("\nPASSO 7: Treinando modelo...")
    net = train_model_improved(net, generator, n_iterations=4000)

    # 8. Salvar modelo
    model_path = os.path.join(OUTPUT_DIR, "trained_dognet_rgb_improved.pth")
    torch.save(net.state_dict(), model_path)
    print(f"\n💾 Modelo salvo em: {model_path}")

    

    # 9. Testar com contagem de sinapses e comparação detalhada
    print("\nPASSO 8: Testando modelo com contagem de sinapses...")
    
    annotations = load_lab_annotations(TEST_CSV_PATH)
    total_synapses = sum(len(coords) for coords in annotations.values())
    images = load_and_standardize_images_rgb(TEST_IMAGES_DIR)
  
    results_summary = []
    detailed_metrics = []
    
    for img_name, img in images.items():
        print(f"\n🔍 Processando {img_name}...")
        
        # Inference com contagem
        prob_map, binary_mask, n_synapses, synapse_coords = inference_with_synapse_counting(
            net, img, patch_size=128, overlap=32, threshold=0.92
        )
        
        # Ground truth
        gt_coords = annotations.get(img_name, [])
        gt_synapses = len(gt_coords)
        
        # Salvar resultados básicos
        imsave(os.path.join(OUTPUT_DIR, f"{img_name}_prob.png"), (prob_map*255).astype(np.uint8))
        imsave(os.path.join(OUTPUT_DIR, f"{img_name}_mask.png"), (binary_mask*255).astype(np.uint8))
        
        # NOVA FUNCIONALIDADE: Criar comparação detalhada
        precision, recall, f1, tp, fn, fp = create_ground_truth_vs_detection_comparison(
            img, gt_coords, synapse_coords, img_name, OUTPUT_DIR
        )
        
        # Visualização melhorada original
        plt.figure(figsize=(20,6))
        
        plt.subplot(141)
        plt.imshow(img.transpose(1,2,0))
        plt.title(f'Imagem Original\n{img_name}')
        plt.axis('off')
        
        plt.subplot(142)
        plt.imshow(prob_map, cmap='hot')
        plt.title(f'Mapa de Probabilidade\nMax: {prob_map.max():.3f}')
        plt.colorbar()
        plt.axis('off')
        
        plt.subplot(143)
        plt.imshow(binary_mask, cmap='gray')
        plt.title(f'Máscara Binária\nPixels: {np.sum(binary_mask)}')
        plt.axis('off')
        
        plt.subplot(144)
        plt.imshow(img.transpose(1,2,0))
        # Marcar sinapses detectadas
        if synapse_coords:
            synapse_y, synapse_x = zip(*synapse_coords)
            plt.scatter(synapse_x, synapse_y, c='magenta', s=70, alpha=0.95, marker='x')
        plt.title(f'Sinapses Detectadas: {n_synapses}\nGround Truth: {gt_synapses}')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{img_name}_complete_results.png"), dpi=150, bbox_inches='tight')
        plt.close()
        
        # Salvar coordenadas das sinapses
        if synapse_coords:
            coords_df = pd.DataFrame(synapse_coords, columns=['Y', 'X'])
            coords_df.to_csv(os.path.join(OUTPUT_DIR, f"{img_name}_detected_synapses.csv"), index=False)
        
        # Estatísticas detalhadas
        print(f"   📊 RESULTADOS PARA {img_name}:")
        print(f"      Sinapses detectadas: {n_synapses}")
        print(f"      Ground truth: {gt_synapses}")
        print(f"      Precisão: {precision:.3f}")
        print(f"      Recall: {recall:.3f}")
        print(f"      F1-Score: {f1:.3f}")
        print(f"      True Positives: {tp}")
        print(f"      False Negatives: {fn}")
        print(f"      False Positives: {fp}")
        print(f"      Prob map range: [{prob_map.min():.4f}, {prob_map.max():.4f}]")
        print(f"      Pixels positivos: {np.sum(binary_mask)}")
        
        results_summary.append({
            'image': img_name,
            'detected': n_synapses,
            'ground_truth': gt_synapses,
            'prob_max': prob_map.max(),
            'pixels_positive': np.sum(binary_mask)
        })
        
        detailed_metrics.append({
            'image': img_name,
            'detected': n_synapses,
            'ground_truth': gt_synapses,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': tp,
            'false_negatives': fn,
            'false_positives': fp,
            'prob_max': prob_map.max(),
            'pixels_positive': np.sum(binary_mask)
        })

    # 10. Resumo final com métricas detalhadas
    print("\n" + "="*80)
    print("📊 RESUMO FINAL DOS RESULTADOS COM MÉTRICAS DETALHADAS")
    print("="*80)
    
    summary_df = pd.DataFrame(results_summary)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "results_summary.csv"), index=False)
    
    # Salvar métricas detalhadas
    detailed_df = pd.DataFrame(detailed_metrics)
    detailed_df.to_csv(os.path.join(OUTPUT_DIR, "detailed_metrics.csv"), index=False)
    
    total_detected = summary_df['detected'].sum()
    total_gt = summary_df['ground_truth'].sum()
    
    # Calcular métricas globais
    total_tp = detailed_df['true_positives'].sum()
    total_fn = detailed_df['false_negatives'].sum()
    total_fp = detailed_df['false_positives'].sum()
    
    global_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    global_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    global_f1 = 2 * global_precision * global_recall / (global_precision + global_recall) if (global_precision + global_recall) > 0 else 0.0
    
    # Métricas médias por imagem
    avg_precision = detailed_df['precision'].mean()
    avg_recall = detailed_df['recall'].mean()
    avg_f1 = detailed_df['f1_score'].mean()
    
    print(f"📈 MÉTRICAS GLOBAIS:")
    print(f"   Total sinapses detectadas: {total_detected}")
    print(f"   Total ground truth: {total_gt}")
    print(f"   Total True Positives: {total_tp}")
    print(f"   Total False Negatives: {total_fn}")
    print(f"   Total False Positives: {total_fp}")
    print(f"   Precisão Global: {global_precision:.3f}")
    print(f"   Recall Global: {global_recall:.3f}")
    print(f"   F1-Score Global: {global_f1:.3f}")
    
    print(f"\n📊 MÉTRICAS MÉDIAS POR IMAGEM:")
    print(f"   Precisão Média: {avg_precision:.3f} ± {detailed_df['precision'].std():.3f}")
    print(f"   Recall Médio: {avg_recall:.3f} ± {detailed_df['recall'].std():.3f}")
    print(f"   F1-Score Médio: {avg_f1:.3f} ± {detailed_df['f1_score'].std():.3f}")
    
    # Salvar resumo final
    final_summary = {
        'total_detected': total_detected,
        'total_ground_truth': total_gt,
        'total_true_positives': total_tp,
        'total_false_negatives': total_fn,
        'total_false_positives': total_fp,
        'global_precision': global_precision,
        'global_recall': global_recall,
        'global_f1_score': global_f1,
        'average_precision': avg_precision,
        'average_recall': avg_recall,
        'average_f1_score': avg_f1,
        'precision_std': detailed_df['precision'].std(),
        'recall_std': detailed_df['recall'].std(),
        'f1_score_std': detailed_df['f1_score'].std()
    }
    
    final_summary_df = pd.DataFrame([final_summary])
    final_summary_df.to_csv(os.path.join(OUTPUT_DIR, "final_summary_metrics.csv"), index=False)
    
    print(f"\n📁 Todos os resultados salvos em: {OUTPUT_DIR}")
    print("   - results_summary.csv: Resumo básico")
    print("   - detailed_metrics.csv: Métricas detalhadas por imagem")
    print("   - final_summary_metrics.csv: Métricas globais e estatísticas")
    print("   - *_comparison_detailed.png: Comparações visuais detalhadas")
    print("   - *_complete_results.png: Resultados completos originais")
    print("🎉 Pipeline melhorado com comparação visual completo com sucesso!")

except Exception as e:
    print(f"\n❌ Erro no pipeline: {e}")
    import traceback
    traceback.print_exc()