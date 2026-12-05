# RP2 — Alagamentos em São Paulo

Projeto em Python para estudar a suscetibilidade a registros de alagamento por bacia hidrográfica e dia no município de São Paulo. Integra dados do GeoSampa, precipitação do INMET e índices climáticos ENSO/RONI, incluindo atributos de relevo, uso do solo e histórico de ocorrências.

O trabalho contempla processamento e validação das fontes, construção das bases e comparação de modelos de aprendizado de máquina, incluindo Random Forest e XGBoost, com avaliação temporal. A ausência de registro não comprova ausência de alagamento.

## Estrutura

- `src/processamento/`: preparação dos dados e extração de atributos.
- `src/bases/`: construção das bases por bacia/dia.
- `src/modelagem/`: treinamento, comparação e previsão.
- `src/validacao/`: verificações dos dados e modelos.
- `tests/`: testes automatizados.
- `data/`, `models/` e `reports/`: dados locais, modelos e resultados, ignorados pelo Git.

## Como começar

Na raiz do projeto, crie um ambiente virtual e instale as dependências (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Disponibilize as fontes locais em `data/raw/geosampa/` e `data/raw/clima/`, respeitando os caminhos esperados pelos módulos. Para executar o processamento, a validação e o modelo de referência:

```powershell
.\.venv\Scripts\python.exe -m src.processamento.processar
.\.venv\Scripts\python.exe -m src.validacao.validar
.\.venv\Scripts\python.exe -m src.modelagem.treinar_modelo
```

Para rodar os testes: `.\.venv\Scripts\python.exe -m unittest discover -s tests`.
