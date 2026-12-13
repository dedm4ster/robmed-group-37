# GUI do robô (Windows/Linux)

Aplicação Qt para visualizar o rosto e comandar os quatro Dynamixel. A câmara
usa o MediaPipe Face Landmarker e os três pontos faciais do notebook
`camera_only_codeV3.1.ipynb` (olho esquerdo, olho direito e boca).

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

## Configuração e centragem

As opções da câmara, do barramento, o passo manual e a atribuição Pan/Tilt são
guardadas em `robot_config.json`, junto à aplicação.

Use **Exportar configuração…** para guardar uma cópia JSON e
**Importar configuração…** para carregar uma. A importação só está disponível
com motores e câmara desligados e com a centragem parada.

O caminho predefinido do modelo é `face_landmarker.task`. Se o ficheiro não
existir, a aplicação tenta descarregá-lo automaticamente quando a câmara é
iniciada. O campo **Modelo** permite escolher outro ficheiro `.task`.

1. Ligue os motores e a câmara e mantenha o rosto visível.
2. Ajuste o **Passo manual** (por exemplo 2°).
3. Use os botões **−** e **+** de cada motor para experimentar o movimento.
   Observe qual motor move o rosto na horizontal e qual o move na vertical.
4. Escolha o motor, o eixo **Pan** ou **Tilt** e o sentido observado ao clicar
   em **+**. Clique **Guardar atribuição**.
5. Repita para o outro eixo. Pan e Tilt têm de ser motores distintos.
6. Ajuste o **Passo seguimento** (por exemplo 0,25°) e clique
   **Iniciar centragem**. Só os motores Pan e Tilt se movem; os restantes
   mantêm a posição. Se o rosto desaparecer, Pan e Tilt param na última posição.

O sentido escolhido indica para onde o rosto se move na imagem quando o ângulo
aumenta. Se a atribuição ficar invertida, basta voltar a guardar o mesmo motor
com o sentido contrário.

O programa procura IDs 1–4 e continua com os que responderem; IDs sem resposta
ficam indicados no estado do barramento e não podem ser atribuídos a um eixo.

O seguimento usa o ponto médio dos olhos (landmarks 33 e 263), com alvo em
50% da largura e 42% da altura, como na notebook V3.1. Não controla distância,
tamanho da face nem o eixo Z. O controlo usa passos fixos, sem calibração
automática da resposta por grau. Os limites de movimento por motor continuam
ativos. Se mudares a origem da câmara ou o modelo, volta a confirmar a
atribuição Pan/Tilt.

## Controlos e avisos

- O zero temporário de cada motor é a posição lida ao ligar. Os limites de
  movimento são aplicados relativamente a esse zero.
- O controlador continua a rejeitar alvos fora do intervalo de posição de uma
  volta do motor. Confirme os limites mecânicos reais antes de alargar os limites
  configuráveis.
- Desligar torque ou fechar a aplicação pode fazer o braço ceder sob gravidade.
  Apoie-o mecanicamente durante os testes; esta aplicação não substitui uma
  paragem de emergência física.
