# RobMed — Grupo 37

Repositório do projeto do Grupo 37 para Robótica Médica. Reúne a aplicação Qt
de centragem facial para um braço Dynamixel e os materiais práticos da cadeira.

## Projeto

A aplicação `project/face_centering.py` usa uma webcam local e MediaPipe para
detetar o ponto médio dos olhos (landmarks 33 e 263). O utilizador seleciona
os motores Dynamixel XL430 para os eixos X (pan) e Y (tilt), com sentido
configurável. O alvo é 50% da largura e 42% da altura da imagem.

Opcionalmente, o par Z é modelado como um braço planar de dois elos:
`L1=13 cm` (ombro, ID3) e `L2=11 cm` (cotovelo, ID2). A separação aparente
entre os olhos continua a ser o sinal de erro; um ganho converte esse erro num
pequeno deslocamento de alcance em Z, e a cinemática inversa calcula os dois
ângulos mantendo a altura atual. A separação dos olhos é uma referência visual
relativa (sensível à rotação da cabeça), não uma distância métrica em
centímetros; para medir, mantém o rosto de frente para a câmara.

Os objetivos Z são acumulados a partir do último alvo comandado para ajudar a
vencer o atrito estático. A diferença entre o alvo e o encoder fica limitada a
3° (sem ultrapassar o limite angular Z configurado). O diagnóstico distingue o
Sync Write transmitido das leituras de `GOAL_POSITION`, `PRESENT_POSITION` e
torque dos motores e mostra também PWM/esforço. Os motores Z usam Kp de posição
640 por omissão; X/Y mantêm o Kp configurado (180 por omissão). A transmissão,
por si só, não prova que o motor se moveu.

Para configurar Z, seleciona o sinal angular de cada junta. Com o torque
desligado, estende e alinha os dois elos horizontalmente na direção +Z; liga os
motores e carrega em **Calibrar zero cinemático**. Esta pose é a extensão máxima.
Depois, desliga os motores, coloca o braço numa pose ligeiramente dobrada e
volta a ligá-los para deixar margem de movimento nos dois sentidos. Apoia o
braço durante estes passos. Coloca a pessoa à distância pretendida e carrega em
**Usar atual como alvo**. Confirma os sentidos com movimentos Z pequenos antes
de ativar o seguimento automático. Os limites angulares continuam relativos à
posição dos motores ao ligar.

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
