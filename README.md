# ReconhecimentoFacial-Aula03
Exercício: usar 3 fotos — 2 da mesma pessoa (situações diferentes) e 1 de pessoa diferente — para:

escolher uma como referência e calcular o vetor (embedding);

testar o reconhecimento com as outras duas;

imprimir os vetores e as distâncias/resultado de cada comparação.

As imagens ficam em images/ (ex.: images/Mulher_Direita.png, images/Mulher_Esquerda.png, images/elon1.jpg).
O script principal é face_trio_test.py.


# Preparar ambiente (Windows, Python 3.9 x64)

# dentro da pasta do projeto
py -3.9 -m venv .venv
.\.venv\Scripts\Activate

# Se não tiver o launcher py, use:
python -m venv .venv
.\.venv\Scripts\Activate


# Instalar dependências
python -m pip install --upgrade pip setuptools wheel

# versões compatíveis com cp39
pip install numpy==1.23.5 opencv-python==4.8.1.78

# dlib via wheel (já incluso na pasta do projeto)
pip install .\dlib-19.22.99-cp39-cp39-win_amd64.whl

# bibliotecas do reconhecimento facial
pip install face-recognition face-recognition-models


# Rodar teste para ver as imagens
python .\face_trio_test.py --ref images/Mulher_Direita.png --same images/Mulher_Esquerda.png --diff images/elon1.jpg --model cnn --tol 0.6 --show

obs :
--ref : foto escolhida como referência (gera o vetor base).
--same: outra foto da mesma pessoa (deve dar match com a referência).
--diff: foto de pessoa diferente (deve NÃO dar match).
--model {hog|cnn}: cnn é mais robusto para rostos pequenos/angulados.
--tol: tolerância (padrão 0.6). Quanto menor, mais rígido.
--show: abre janelas com as imagens processadas (feche para encerrar).

# Trocar as imagens 
Basta apontar caminhos diferentes nas flags --ref, --same, --diff.

Exemplo: 
python .\face_trio_test.py --ref images/pessoa1_a.jpg --same images/pessoa1_b.jpg --diff images/pessoa2.jpg --model cnn --tol 0.6 --show


# Sair do venv
deactivate

