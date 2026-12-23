# Detecção de Objetos com YOLOv8 e Transfer Learning (DIO.me)

Projeto desenvolvido para o desafio de criação de base de dados e treinamento da rede YOLO na plataforma **DIO.me**. O objetivo é aplicar *transfer learning* sobre o modelo pré-treinado **YOLOv8n** para detectar duas classes customizadas (`cat` e `guitar`) e combinar essas detecções com as classes originais da base **COCO** na inferência final.

---

## Resultado em Cenário Real

Inferência combinada executada sobre uma imagem fora da base de treino, unindo o modelo pré-treinado do COCO (azul) ao modelo retreinado (verde):

![Resultado da detecção combinada](resultados/resultado_readme.jpg)

* **`[COCO] person`**: confiança `0.87`
* **`[Custom] guitar`**: confiança `0.76`

---

## Base de Dados e Rotulagem

* **Origem:** Dataset **Gatos e Guitarras** estruturado e rotulado no [Roboflow Universe](https://universe.roboflow.com/juans-workspace-e6lyg/gatos-e-guitarras/dataset/dataset) (licença CC BY 4.0).
* **Classes (`nc = 2`):** `cat` e `guitar`.
* **Formato:** Exportado em padrão YOLOv8 (`train`, `valid`, `test` e `data.yaml`).
* **Rebalanceamento:** A exportação inicial continha 16 imagens de treino e 28 de validação. No notebook, os conjuntos foram reunidos e redistribuídos em **80% treino (35 imagens)** e **20% validação (9 imagens)**, mantendo 2 imagens separadas para teste.

---

## Experimento e Métricas de Validação

O treinamento foi realizado no **Google Colab** com GPU **NVIDIA Tesla T4**, utilizando a biblioteca `ultralytics` (`yolov8n.pt`, 640×640).

Na primeira rodada (`v1`), o desbalanceamento da divisão e o tamanho de lote (`batch=16`) impediram a convergência da classe `guitar`. Na segunda rodada (`v2`), o rebalanceamento para 80/20, a redução do lote para `batch=8` e o congelamento do *backbone* (`freeze=10`) estabilizaram o aprendizado ao longo de 100 épocas.

| Rodada | Configuração Principal | Classe | Precisão (P) | Recall (R) | mAP@50 | mAP@50-95 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **v1** | 16 treino / 28 val, 60 épocas, `batch=16` | `all` | 0,466 | 0,717 | 0,467 | 0,264 |
| **v1** | — | `cat` | 0,811 | 0,955 | 0,827 | 0,478 |
| **v1** | — | `guitar` | 0,121 | 0,478 | 0,108 | 0,051 |
| **v2** | 35 treino / 9 val, 100 épocas, `batch=8`, `freeze=10` | **`all`** | **0,851** | **0,909** | **0,965** | **0,511** |
| **v2** | — | **`cat`** | **0,702** | **0,875** | **0,930** | **0,521** |
| **v2** | — | **`guitar`** | **1,000** | **0,944** | **1,000** | **0,500** |

---

## Testes e Limitações Observadas

* **Conjunto de teste (`test/images`):** O modelo detectou corretamente um gato (`cat`, confiança `0.82`) e evitou falso positivo em uma placa impressa contendo a fotografia de um gato.
* **Cena real (`juan gato guitarra.jpeg`):** A classe nova `guitar` e a classe pré-treinada `person` foram detectadas com boa precisão. O gato preto no colo não atingiu o limiar de confiança (`0.35`) devido à oclusão parcial, postura vertical e baixo contraste da pelagem — comportamento esperado em bases reduzidas (35 imagens de treino).

---

## Estrutura do Repositório

```text
.
├── Treinamento_da_Rede_YOLO.ipynb   # Notebook completo (Colab)
├── resultados/
│   └── resultado_readme.jpg         # Imagem de inferência combinada (COCO + Custom)
└── README.md
## Como Reproduzir

1. Abra o arquivo `Treinamento_da_Rede_YOLO.ipynb` no **Google Colab**.

2. Ative a aceleração por hardware em **Ambiente de execução → Alterar tipo de ambiente de execução → GPU T4**.

3. Baixe o dataset no formato YOLOv8 pelo link do Roboflow acima e coloque-o no seu Google Drive (ou ajuste a variável `DRIVE_DATASET` no notebook).

4. Execute as células em sequência para treinar, salvar os pesos (`best.pt`) e rodar a inferência combinada.

## Tecnologias Utilizadas

- **Python 3 e Google Colab** (GPU Tesla T4)
- **Ultralytics YOLOv8** (PyTorch)
- **Roboflow** (organização e exportação do dataset)
- **OpenCV e Matplotlib** (desenho das caixas delimitadoras e visualização)
