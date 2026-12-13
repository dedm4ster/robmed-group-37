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

## Configuração e calibração

As opções de câmara, caminho do modelo, porta, baud rate, passo manual, limites
e parâmetros dos motores e dados de calibração são guardados automaticamente em
`robot_config.json`, junto à aplicação.

Use **Exportar configuração…** para guardar uma cópia JSON noutro local e
**Importar configuração…** para carregar uma cópia. A importação valida o ficheiro,
substitui a configuração local e só está disponível com os motores e a câmara
desligados. A calibração importada só fica ativa depois de validar a pose ao ligar
os motores.

O caminho predefinido do modelo é `face_landmarker.task`. Se o ficheiro não
existir, a aplicação tenta descarregá-lo automaticamente quando a câmara é
iniciada. O campo **Modelo** permite escolher outro ficheiro `.task`.

1. Ligue os motores e a câmara e mantenha o rosto visível.
2. Ponha o robô e a pessoa na pose/distância desejadas para o seguimento.
3. Escolha um ID e clique **Registar antes**. Mova esse motor pelos controlos
   manuais pelo menos 4° (máximo 15°), sem mexer nos outros motores nem na cabeça.
4. Quando o movimento parar, clique **Registar efeito**. A aplicação calcula a
   alteração X/Y/Z por grau e guarda a medição automaticamente.
5. Regresse manualmente à pose de referência e repita para cada motor. A aplicação
   escolhe os três eixos mais independentes; o quarto fica fixo.
6. Quando indicar que a calibração XYZ está pronta e a pose de referência foi
   recuperada, clique **Iniciar seguimento**. Se perder o rosto, o robô mantém
   a última pose.

Os coeficientes X/Y/Z são calculados pela calibração visual, guardados e usados
internamente pelo seguimento; a tabela é apenas informativa. O seguimento usa os
três motores mais independentes e mantém o quarto fixo.

Cada painel de motor permite configurar o swing (limites mínimo/máximo relativos
ao zero), o centro/offset, a direção lógica e os perfis máximos de velocidade e
aceleração. O offset é relativo à posição lida quando os motores ligam; alterar
a direção inverte o sinal e atualiza a calibração visual guardada.

X/Y vêm do ponto médio dos olhos face ao alvo do notebook; Z é estimado pela
separação aparente entre os olhos (alvo de 20% da largura da imagem). Z é relativo,
não uma distância métrica. A calibração depende da pose do braço, da câmara e da
distância do rosto; se estas condições ou a porta/modelo mudarem, calibre novamente.

## Controlos e avisos

- O zero temporário de cada junta é a posição lida ao ligar; pode redefini-lo
  com **Definir zero na pose atual**. Redefinir os zeros invalida a calibração.
- Os limites mínimo/máximo são configuráveis por motor, relativos ao zero, e
  começam em ±30°. O intervalo configurável é limitado a ±180°; o passo manual
  começa em 2°. Estes limites de software não substituem limites mecânicos.
- O controlador continua a rejeitar alvos fora do intervalo de posição de uma
  volta do motor. Confirme os limites mecânicos reais antes de alargar os limites
  configuráveis.
- A calibração não move os motores automaticamente: o operador usa os controlos
  manuais e regista as medições.
- O seguimento automático controla três motores; o quarto mantém a pose.
- Desligar torque ou fechar a aplicação pode fazer o braço ceder sob gravidade.
  Apoie-o mecanicamente durante os testes; esta aplicação não substitui uma
  paragem de emergência física.
