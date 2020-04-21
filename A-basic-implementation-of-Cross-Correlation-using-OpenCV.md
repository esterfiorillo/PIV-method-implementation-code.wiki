### A basic implementation of Cross Correlation using OpenCV

Uma primeira tentativa de implementação da correlação cruzada usando OpenCV. São alguns passos simples:
* abre as imagens;
* fatia o pedaço que quero procurar da imagem 1;
* fatia a janela de buscas da imagem 2;
* crio a imagem resultado (provavelmente dá pra fazer melhor);
* chamo a função de correlação do OpenCV (```cv2.templateMatching```); 
* exibo o resultado usando Matplotlib.

```python
#!/usr/bin/env python3

# General tests using OpenCV
#
# - Read two images
# - Define the investigation window
# - Apply cross-correlation on them

import cv2
import numpy as np
from matplotlib import pyplot as plt

# Prints opencv version
print("Using openCV version "+cv2.__version__)

# Read the two images in grayscale since
# color information is of no value for the algorithm
# and to avoid waste of memory
im1 = cv2.imread('img/exp1_001_1.png', cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread('img/exp1_001_2.png', cv2.IMREAD_GRAYSCALE)

# slice the template (random values)
template = im1[100:120, 100:120]
searchim = im2[80:140, 80:140]

# use opencv2 cross-correlation algorithm
# https://docs.opencv.org/2.4/doc/tutorials/imgproc/histograms/template_matching/template_matching.html

# result – Map of comparison results. It must be single-channel 32-bit floating-point.
# If image is W \times H and templ # is w \times h , then result is (W-w+1) \times (H-h+1).
s1 = np.shape(searchim)
s2 = np.shape(template)

ressize = [s1[0]-s2[0]+1, s1[1]-s2[1]+1]
imresult = np.zeros(ressize)

imresult = cv2.matchTemplate(searchim, template, cv2.TM_CCORR_NORMED) #TM_CCORR

# Normalize results
# imresult = cv2.normalize(imresult, imresult, 0, 1, cv2.NORM_MINMAX, -1)

# Show original image and result
plt.imshow(imresult, cmap='gray')
plt.show()
```
A referência: [Tutorial OpenCV.](https://docs.opencv.org/2.4/doc/tutorials/imgproc/histograms/template_matching/template_matching.html)

### Comentários
Notem que a função ```templateMatching``` além de fazer a busca, por definição, na imagem completa, permite 
diferentes tipos de correlação. Eu usei ```TM_CCORR_NORMED```. Na documentação tem outras opções e até 
deixei outra comentada no código.

Em tempo: nós não usamos cores. Então, abrir a imagem em formato grayscale (tá comentado lá o porquê).

Outra coisa, não vale a pena obviamente usar a imagem resultado toda pra busca, é perda de tempo demais. O que 
podemos fazer é gerar slices fazendo _shallo copy_ da imagem original. Aí não gasta memória nem tempo copiando 
bytes pra lá e pra cá internamente.

**Tópico avançado**: Acho que o programa tentou usar recursos gráficos de GPU automaticamente no meu computador, 
pois quando cometi um erro de sintaxe me mostrou um output a mais descrevendo sobre o OpenCL instalado na minha 
máquina. Depois investigo isso.
