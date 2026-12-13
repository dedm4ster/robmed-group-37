# GUI do robô (Windows/Linux)

Aplicação Qt para visualizar o rosto e comandar os quatro Dynamixel. A deteção
usa o classificador Haar frontal incluído com OpenCV; não requer MediaPipe nem
um ficheiro de modelo separado.

## Instalação no Windows

Recomenda-se Python 3.11. Abra PowerShell nesta pasta:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-gui.txt
python robot_gui.py
```

Se a ativação do ambiente estiver bloqueada:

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

Selecione a porta serial, baud rate `1000000` e a origem da câmara. A origem
predefinida é o stream ESP32 usado pelo notebook:

```text
http://10.251.0.193:81/stream
```

Também pode indicar o índice de uma câmara local, por exemplo `0`. Os IDs dos
motores estão assumidos como `1, 2, 3, 4`.

## Configuração e calibração

As opções de câmara, porta, baud rate, passo manual e dados de calibração são
guardados automaticamente em `robot_config.json`, junto à aplicação.

1. Ligue os motores e a câmara; mantenha o rosto visível e imóvel.
2. Apoie mecanicamente o braço e mantenha pessoas fora da zona de movimento.
3. Clique **Calibrar motores**. O programa mantém a pose atual, testa cada motor
   individualmente com um movimento de 2° e regressa à pose inicial.
4. A aplicação calcula o efeito de cada motor na posição do centro facial,
   escolhe os dois eixos mais independentes e guarda a calibração no JSON.
5. Clique **Iniciar seguimento** para centrar o rosto. Se o rosto deixar de ser
   detetado, o robô deixa de receber novos alvos e mantém a última posição.

A calibração local depende da pose do braço, da câmara e da distância do rosto.
Se a pose, a porta, o baud rate ou a origem da câmara mudar, será necessário
calibrar novamente. O detetor Haar é simples e pode falhar com rostos de perfil
ou iluminação fraca.

## Controlos e avisos

- O zero temporário de cada junta é a posição lida ao ligar; pode redefini-lo
  com **Definir zero na pose atual**. Redefinir os zeros invalida a calibração.
- O limite inicial de movimento é ±30° relativo ao zero e o passo manual começa
  em 2°. Estes valores não substituem limites mecânicos.
- A calibração ativa torque nos quatro motores para manter a pose enquanto
  testa uma junta. O seguimento automático controla dois eixos; os restantes
  mantêm a pose.
- Desligar torque ou fechar a aplicação pode fazer o braço ceder sob gravidade.
  Apoie-o mecanicamente durante os testes; esta aplicação não substitui uma
  paragem de emergência física.
