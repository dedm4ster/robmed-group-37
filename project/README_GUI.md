# GUI do robô (Windows/Linux)

Esta primeira versão inclui:

- pré-visualização da câmara;
- MediaPipe Face Landmarker, com os pontos dos olhos e da boca do notebook
  `camera_only_codeV3.1.ipynb`;
- estado dos quatro motores Dynamixel;
- movimento manual de cada motor por alvo angular ou pequenos incrementos.

O seguimento facial é visual nesta versão: **a deteção ainda não comanda
automaticamente os motores**. Primeiro valide a câmara, a comunicação e o
sentido dos movimentos manuais.

## Instalação no Windows

Recomenda-se Python 3.11, como no ambiente em que o notebook foi testado.
Abra PowerShell nesta pasta e execute:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-gui.txt
python robot_gui.py
```

Se a política do PowerShell impedir a ativação do ambiente, pode executar
diretamente:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe robot_gui.py
```

## Instalação no Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-gui.txt
python robot_gui.py
```

Selecione a porta apresentada pela aplicação (por exemplo, `COM4` no Windows,
`/dev/ttyUSB0` ou `/dev/ttyACM0` no Linux) e baud rate `1000000`. Os IDs estão
assumidos como `1, 2, 3, 4`.

## Câmara e modelo facial

Por omissão, a origem da câmara é o URL ESP32 usado pelo notebook:

```text
http://10.251.0.193:81/stream
```

Pode substituí-lo por outro URL ou por um índice de câmara local, por exemplo
`0`. Se `face_landmarker.task` não existir no caminho indicado, a aplicação
tenta descarregá-lo automaticamente para esse caminho na primeira utilização.
É necessária ligação à Internet para esse primeiro descarregamento.

## Controlos manuais e avisos

- Ao ligar, a posição atual de cada motor passa a ser o zero temporário.
- O limite inicial de comandos é ±30° em relação a esse zero; o passo manual
  começa em 2°.
- A aplicação ativa torque apenas no motor comandado e pede torque-off ao
  desligar ou fechar.
- Desligar torque pode fazer o braço ceder sob gravidade. Apoie mecanicamente
  o braço e mantenha pessoas fora da zona de movimento durante os testes.
- Os limites angulares não substituem batentes, validação mecânica nem uma
  paragem de emergência física.
