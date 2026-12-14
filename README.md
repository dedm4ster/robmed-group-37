# RobMed — Grupo 37

Repositório do projeto do Grupo 37 para Robótica Médica. Reúne a aplicação Qt
de centragem facial para um braço Dynamixel e os materiais práticos da cadeira.

## Projeto

A aplicação `project/face_centering.py` usa uma webcam local e MediaPipe para
detetar o ponto médio dos olhos (landmarks 33 e 263). O utilizador seleciona
os motores Dynamixel XL430 para os eixos X (pan) e Y (tilt), com sentido
configurável. O alvo é 50% da largura e 42% da altura da imagem.

Opcionalmente, um par de motores Z pode aproximar ou afastar o braço para
manter a separação aparente entre os olhos num alvo configurável (% da largura
da imagem). O alvo pode ser capturado a partir da distância desejada. O Z usa
passos coordenados e limitados dos motores selecionados; os sentidos devem ser
testados antes de ativar o seguimento automático. A separação dos olhos é uma
estimativa relativa (sensível à rotação da cabeça), não uma distância métrica em
centímetros; para medir, mantém o rosto de frente para a câmara.

Para configurar Z, inicia a câmara, coloca a pessoa à distância pretendida e
carrega em **Usar atual como alvo**. Configura o par de motores e os sentidos
para que **Z+** aumente a separação medida; valida com **Z+ Aproximar** e
**Z− Afastar** em passos pequenos antes de ativar **Controlar distância
automaticamente**. O par inicial é IDs 2 e 3, mas a atribuição e a escala de
cada junta podem ser ajustadas na interface.

O acesso Dynamixel reutiliza `project/dxl_bus.py`. A aplicação não liga os
motores nem inicia a câmara automaticamente: cada subsistema é iniciado pela
interface.

### Executar em Linux

É necessário Python 3.11. Na pasta `project/`, cria o ambiente e instala as
dependências testadas:

```bash
cd project
./setup_venv_linux.sh
.venv311/bin/python face_centering.py
```

O script instala MediaPipe 0.10.21, OpenCV 4.11.0 e NumPy 1.26.4. Esta
combinação foi testada com a webcam e o detector facial; MediaPipe 1.4.0
terminava com `SIGKILL` durante a inicialização do detector.

Para testar apenas a imagem da webcam, sem MediaPipe ou motores:

```bash
.venv311/bin/python camera_preview.py
```

No Linux, a câmara predefinida é `/dev/video0`; outro dispositivo pode ser
indicado com `--device /dev/videoN`.

### Executar em Windows

Instala Python 3.11 e, numa janela PowerShell:

```powershell
cd project
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install --upgrade pip
.\.venv311\Scripts\python.exe -m pip install "PySide6>=6.8" "mediapipe==0.10.21" "opencv-contrib-python==4.11.0.86" "numpy==1.26.4" "dynamixel-sdk>=3.7"
.\.venv311\Scripts\python.exe face_centering.py
```

A webcam predefinida é o índice `0`. O porto Dynamixel pode ser escolhido na
interface. O modelo `face_landmarker.task` é descarregado automaticamente na
primeira inicialização da câmara e não precisa de ser incluído no repositório.

### Configuração e segurança

As opções da interface são guardadas automaticamente num JSON na pasta de
dados do utilizador: `~/.local/share/robotgui/config.json` (ou
`$XDG_DATA_HOME/robotgui/config.json`) em Linux e
`%LOCALAPPDATA%/robotgui/config.json` em Windows.

**Segurança:** apoia mecanicamente o braço antes de ligar o torque. Antes de
ativar Z, confirma com passos manuais pequenos que `Z+` aproxima e `Z−` afasta.
Os limites são relativos à posição dos motores ao ligar, não substituem limites
mecânicos. Quando o torque é desligado, o braço pode ceder sob gravidade. Mantém
pessoas e mãos afastadas da zona de movimento; a aplicação não substitui uma
paragem de emergência física e não é um dispositivo médico.

## Estrutura do repositório

| Pasta | Conteúdo |
|---|---|
| `project/` | GUI PySide6, barramento Dynamixel, configuração e scripts de instalação/teste |
| `week-N/` | Notebooks e código das atividades semanais da cadeira |

## Materiais da cadeira

O repositório também contém os materiais práticos de Robótica Médica da
Faculdade de Ciências da Universidade de Lisboa. Cada pasta `week-N/` mantém
os notebooks e código dessa semana. O guia inicial está em
[`week-1/README.md`](week-1/README.md).
