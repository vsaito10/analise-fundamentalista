"""Dashboard Streamlit dos indicadores fundamentalistas das empresas dos EUA.

Uso:
    streamlit run analise_eua/app_indicadores_eua.py

Os arquivos são organizados como ``<setor>/<empresa>/<ticker>_indicators.xlsx``
e contêm as abas ``indicators_10k`` (anual) e ``indicators_10q`` (trimestral).
Os demonstrativos estão em US$ milhões; o valor de mercado, em US$ milhares.
"""

import shutil
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from curl_cffi.requests import RequestsError
from plotly.subplots import make_subplots
from scipy.stats import norm
from scipy.stats import t as student_t
from yfinance.exceptions import YFException

RAIZ_PADRAO = r"C:\B3\historico-arquivos\indicadores_fundamentalistas_eua"
RAIZ_VALUATIONS = r"C:\B3\historico-arquivos\valuations\atualizado"
RAIZ_PROJECOES = r"C:\B3\historico-arquivos\projecoes"
RAIZ_GRAFO_RECEITA = r"C:\B3\historico-arquivos\grafo_receita"
ALTURA_GRAFO_RECEITA = 1450
# Diferenca de ate meio centavo entre LPA e projecao conta como "em linha"
# (as estimativas sao cotadas em centavos).
TOLERANCIA_LPA = 0.005

SETORES = {
    "energia_eletrica": "Energia elétrica",
    "semicondutores": "Semicondutores",
    "tecnologia": "Tecnologia",
}

PALETA = {
    "light": {
        "serie": [
            "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948",
            "#0097a7", "#8d6e63", "#7cb342", "#ab47bc", "#ff7043", "#5c6bc0", "#26a69a", "#c0ca33",
        ],
        "texto": "#0b0b0b", "texto_2": "#52514e", "grade": "#e5e4e0",
        "positivo": "#2a78d6", "verde": "#1baf7a", "negativo": "#e34948", "neutro": "#8f8e88",
        "hover_bg": "#ffffff", "hover_borda": "#d0d7de",
    },
    "dark": {
        "serie": [
            "#3987e5", "#e87040", "#1fbf85", "#e0a100", "#df6c98", "#2ea043", "#9b8ff0", "#f06a6a",
            "#26c6da", "#bcaaa4", "#9ccc65", "#ce93d8", "#ff8a65", "#7986cb", "#4db6ac", "#dce775",
        ],
        "texto": "#f0f3f6", "texto_2": "#b1bac4", "grade": "#262c36",
        "positivo": "#3987e5", "verde": "#1fbf85", "negativo": "#f06a6a", "neutro": "#8b949e",
        "hover_bg": "#161b22", "hover_borda": "#30363d",
    },
}

PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


@dataclass(frozen=True)
class Metrica:
    label: str
    tipo: str  # usd_bi | pct | pct_decimal | x | usd | dias
    divisor: float = 1.0
    ajuda: str = ""
    delta_color: str = "normal"  # normal | inverse | off

    @property
    def unidade(self) -> str:
        return {"usd_bi": "US$ bi", "pct": "%", "pct_decimal": "%", "x": "x", "usd": "US$", "dias": "dias"}[self.tipo]


@dataclass(frozen=True)
class ResultadoValuation:
    valor: float
    aba_origem: str


# Demonstrativos em US$ milhões; valor de mercado em US$ milhares.
MILHAO_PARA_BILHAO = 1e3
MILHAR_PARA_BILHAO = 1e6
METRICAS = {
    "pl_damodaran": Metrica("P/L Damodaran", "x", 1, "Preço sobre lucro pelo modelo Damodaran", "off"),
    "pl": Metrica("P/L", "x", 1, "Preço sobre lucro por ação", "off"),
    "lpa": Metrica("LPA", "usd", 1, "Lucro por ação diluído (básico quando não há o diluído), "
                   "ajustado por desdobramentos"),
    "lp": Metrica("L/P (earnings yield)", "pct"),
    "ebitda": Metrica("EBITDA", "usd_bi", MILHAO_PARA_BILHAO),
    "margem_liquida": Metrica("Margem líquida", "pct"),
    "margem_bruta": Metrica("Margem bruta", "pct"),
    "margem_operacional": Metrica("Margem operacional", "pct"),
    "margem_ebitda": Metrica("Margem EBITDA", "pct"),
    "pvp": Metrica("P/VPA", "x", 1, "Preço sobre valor patrimonial por ação", "off"),
    "valor_mercado": Metrica("Valor de mercado", "usd_bi", MILHAR_PARA_BILHAO),
    "divida_bruta": Metrica("Dívida bruta", "usd_bi", MILHAO_PARA_BILHAO, delta_color="inverse"),
    "caixa": Metrica("Caixa e equivalentes", "usd_bi", MILHAO_PARA_BILHAO),
    "divida_liquida": Metrica("Dívida líquida", "usd_bi", MILHAO_PARA_BILHAO, delta_color="inverse"),
    "dl_ebitda": Metrica("Dívida líquida / EBITDA", "x", 1, "Menor alavancagem indica menor risco financeiro", "inverse"),
    "dl_pl": Metrica("Dívida líquida / PL", "x", 1, delta_color="inverse"),
    "ev_ebitda": Metrica("EV/EBITDA", "x", 1, "Valor da firma sobre EBITDA", "off"),
    "roe": Metrica("ROE", "pct", 1, "Retorno sobre o patrimônio líquido"),
    "roic": Metrica("ROIC", "pct", 1, "Retorno sobre o capital investido"),
    "fco": Metrica("Fluxo de caixa operacional", "usd_bi", MILHAO_PARA_BILHAO),
    "fci": Metrica("Fluxo de caixa de investimento", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "fcf": Metrica("Fluxo de caixa de financiamento", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "free_cash_flow": Metrica("Free cash flow", "usd_bi", MILHAO_PARA_BILHAO),
    "free_cash_flow_yield": Metrica("Free cash flow yield", "pct"),
    "adjusted_free_cash_flow": Metrica("Adjusted Free Cash Flow", "usd_bi", MILHAO_PARA_BILHAO),
    "sbc": Metrica("SBC", "usd_bi", MILHAO_PARA_BILHAO, delta_color="inverse"),
    "capex": Metrica("Capex", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "net_capex": Metrica("Net capex", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "rd": Metrica("P&D", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "adj_net_capex": Metrica("Net capex ajustado", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "working_capital": Metrica("Capital de giro", "usd_bi", MILHAO_PARA_BILHAO, delta_color="off"),
    "dso": Metrica("DSO", "dias", delta_color="inverse"),
    "dio": Metrica("DIO", "dias", delta_color="inverse"),
    "dpo": Metrica("DPO", "dias", delta_color="off"),
    "cfo_ll": Metrica("CFO/LL", "x"),
    "cfo_ebitda": Metrica("CFO/EBITDA", "x"),
    "accrual_ratio": Metrica("Accrual Ratio", "pct_decimal", 0.01, delta_color="inverse"),
    "fcf_ll": Metrica("FCF/LL", "x"),
    "recebiveis_receita": Metrica("Recebíveis/Receita", "pct_decimal", 0.01, delta_color="inverse"),
    "capex_depreciacao": Metrica("CAPEX/Depreciação", "x", delta_color="off"),
    "reinvestment_rate": Metrica("Taxa de reinvestimento", "pct", delta_color="off"),
    "fcfe": Metrica("FCFE", "usd_bi", MILHAO_PARA_BILHAO),
    "fcff": Metrica("FCFF", "usd_bi", MILHAO_PARA_BILHAO),
    "buyback": Metrica("Recompra de ações", "usd_bi", MILHAO_PARA_BILHAO),
    "dpa": Metrica("Dividendos por ação", "usd"),
    "payout": Metrica("Payout", "pct", 1, "Parcela do lucro distribuída em dividendos", "off"),
}

RANKING = {
    "valor_mercado": "maior", "lp": "maior", "pl": "menor", "ev_ebitda": "menor", "roe": "maior", "roic": "maior",
    "margem_bruta": "maior", "margem_operacional": "maior", "margem_ebitda": "maior", "margem_liquida": "maior",
    "fco": "maior", "free_cash_flow": "maior", "adjusted_free_cash_flow": "maior", "free_cash_flow_yield": "maior",
    "dpa": "maior", "buyback": "maior",
    "dl_ebitda": "menor", "dl_pl": "menor",
}
CATEGORIAS_RANKING = {
    "Todos": list(RANKING),
    "Valuation": ["valor_mercado", "pl", "lp", "ev_ebitda"],
    "Rentabilidade": ["roe", "roic", "margem_bruta", "margem_operacional", "margem_ebitda", "margem_liquida"],
    "Caixa": ["fco", "free_cash_flow", "adjusted_free_cash_flow", "free_cash_flow_yield"],
    "Proventos": ["dpa", "buyback"],
    "Endividamento": ["dl_ebitda", "dl_pl"],
}
SO_POSITIVOS = ("pl", "ev_ebitda")
MARGENS = ("margem_bruta", "margem_operacional", "margem_ebitda", "margem_liquida")

# Modelos com layout 03_DCF: preco-alvo na celula especifica dessa aba.
CELULAS_03_DCF = {
    "amd": "B51", "avgo": "B51", "broadcom": "B51",
    "amat": "B51", "applied_materials": "B51",
    "ceg": "B51", "constellation": "B51", "nrg": "B51", "tln": "B51",
    "kla_corporation": "B51", "klac": "B51",
    "lam_research": "B51", "lrcx": "B51",
    "talen": "B51", "vst": "B51", "vistra": "B51", "oklo": "B55",
    "cadence": "B51", "cdns": "B51",
    "intel": "B51", "intc": "B51", "micron": "B51", "mu": "B51",
    "marvell": "B51", "mrvl": "B51",
    "nvidia": "B52", "nvda": "B52",
    "netflix": "B51", "nflx": "B51",
    "palantir": "B51", "pltr": "B51",
    "cloudflare": "B51", "net": "B51",
    "datadog": "B51", "ddog": "B51",
    "adobe": "B51", "adbe": "B51",
    "servicenow": "B51", "now": "B51",
    "ge_vernova": "B51", "gev": "B51",
    "bwxt": "B51",
    "bloom_energy": "B51", "be": "B51",
    "qualcomm": "B51", "qcom": "B51",
    "synopsys": "B51", "snps": "B51",
}

# Alguns arquivos antigos trazem caracteres acentuados corrompidos. A normalização
# abaixo identifica a coluna pelo conteúdo e produz nomes internos estáveis.
COLUNAS = {
    "p/l damodaran": "pl_damodaran", "p/l": "pl", "l/p": "lp", "ebitda": "ebitda",
    "margem liquida": "margem_liquida", "margem bruta": "margem_bruta",
    "margem operacional": "margem_operacional", "margem ebitda": "margem_ebitda",
    "p/vpa": "pvp", "valor de mercado": "valor_mercado",
    "divida bruta": "divida_bruta", "caixa e equivalentes": "caixa", "divida liquida": "divida_liquida",
    "divida liquida/ebitda": "dl_ebitda", "divida liquida/pl": "dl_pl", "ev/ebitda": "ev_ebitda",
    "roe": "roe", "roic": "roic", "fco": "fco", "fci": "fci", "fcf": "fcf",
    "free cash flow": "free_cash_flow", "free cash flow yield": "free_cash_flow_yield",
    "adjusted free cash flow": "adjusted_free_cash_flow", "sbc": "sbc",
    "capex": "capex", "net capex": "net_capex",
    "r&d": "rd", "adj net capex": "adj_net_capex", "working capital": "working_capital",
    "dso": "dso", "dio": "dio", "dpo": "dpo",
    "fco/ll": "cfo_ll", "fco/ebitda": "cfo_ebitda", "accrual ratio": "accrual_ratio",
    "free cash flow/ll": "fcf_ll", "recebiveis/receita": "recebiveis_receita",
    "capex/depreciacao": "capex_depreciacao",
    "reinvestment rate": "reinvestment_rate", "fcfe": "fcfe", "fcff": "fcff", "buyback": "buyback",
    "dpa": "dpa", "payout": "payout",
}


# Mes de encerramento do 1o trimestre fiscal de cada empresa, conforme as anotacoes do
# notebook sec-api-eua.ipynb ("1Q -> Lancamento em ..."). Os demais trimestres seguem de
# 3 em 3 meses; empresas fora da lista usam o ano-calendario (1T = marco).
MES_1T_FISCAL = {
    "nvda": 4, "amd": 3, "intc": 3, "mu": 12, "avgo": 2, "mrvl": 5, "qcom": 12,
    "cdns": 3, "snps": 1,
    "amat": 1, "klac": 9, "lrcx": 9,
    "ceg": 3, "vst": 3, "tln": 3, "oklo": 3, "nrg": 3,
    "amzn": 3, "aapl": 12, "googl": 3, "meta": 3, "msft": 9, "nflx": 3,
    "pltr": 3, "net": 3, "ddog": 3,
}


def periodo_trimestral(datas, ticker: str) -> pd.Series:
    """Rotulo ``AAAATq`` do trimestre fiscal da empresa.

    ``AAAA`` e o ano em que o exercicio fiscal termina (o mesmo dos rotulos anuais do
    10-K) e ``q`` o trimestre fiscal. Ex.: NVIDIA (1T = abril), periodo encerrado em
    julho/2026 -> ``2027T2``.
    """
    datas = pd.to_datetime(pd.Series(datas), errors="coerce").reset_index(drop=True)
    mes_1t = MES_1T_FISCAL.get(ticker.lower(), 3)
    # A data bruta da SEC pode cair alguns dias depois (mes seguinte) ou antes (mes
    # anterior) do mes de encerramento: aproxima para o mes do ciclo da empresa.
    ajuste = ((datas.dt.month - mes_1t) % 3).map({0: 0, 1: -1, 2: 1})
    meses = datas.dt.year * 12 + datas.dt.month - 1 + ajuste
    ano, mes = meses // 12, meses % 12 + 1
    trimestre = ((mes - mes_1t) % 12) // 3 + 1
    mes_fim_exercicio = (mes_1t + 8) % 12 + 1
    ano_fiscal = ano + (mes > mes_fim_exercicio).astype("Int64")
    rotulo = ano_fiscal.astype("Int64").astype(str) + "T" + trimestre.astype("Int64").astype(str)
    return rotulo.where(datas.notna())


# Texto curto da aba "Sobre a empresa", por ticker (nome do arquivo <ticker>_indicators.xlsx).
SOBRE_EMPRESA = {
    "cdns": "A Cadence Design Systems desenvolve softwares de EDA (automação de projeto eletrônico), usados por fabricantes "
            "como Nvidia, Apple e Qualcomm para projetar, simular e verificar chips antes da fabricação. Também vende "
            "hardware de emulação e prototipagem, licencia blocos de propriedade intelectual (IP) de semicondutores e tem "
            "softwares de análise de sistemas (térmica, eletromagnética e fluidodinâmica). A receita vem em grande parte de "
            "licenças recorrentes de longo prazo, e a empresa divide com a Synopsys a liderança desse mercado.",
    "snps": "A Synopsys é a maior empresa de softwares de EDA (automação de projeto eletrônico), ferramentas usadas para "
            "projetar e verificar chips, e uma das maiores fornecedoras de blocos de propriedade intelectual (IP) de "
            "semicondutores, como interfaces USB, PCIe e memória. Em 2025 concluiu a compra da Ansys, líder em software de "
            "simulação de engenharia, ampliando sua atuação do projeto do chip para o projeto do sistema completo. A receita "
            "vem principalmente de licenças recorrentes, e a empresa divide com a Cadence a liderança desse mercado.",
    "ceg": "A Constellation Energy é a maior geradora de energia livre de carbono dos Estados Unidos e a maior operadora de "
           "usinas nucleares do país. Vende eletricidade no atacado e diretamente para empresas, governos e residências, e "
           "fecha contratos de longo prazo com grandes consumidores, como data centers de empresas de tecnologia. Também tem "
           "usinas a gás natural, hidrelétricas, eólicas e solares, e ampliou sua base de geração com a compra da Calpine, "
           "concluída em 2026.",
    "nrg": "A NRG Energy é uma empresa integrada de energia que gera eletricidade e a vende no varejo para residências e "
           "empresas, principalmente no Texas e no Leste dos Estados Unidos, com marcas como Reliant, Green Mountain e "
           "Direct Energy. Também oferece serviços residenciais pela Vivint (segurança e automação) e vende gás natural. "
           "O modelo combina usinas próprias, principalmente a gás, com uma grande carteira de clientes de varejo.",
    "oklo": "A Oklo desenvolve pequenos reatores nucleares de fissão rápida (a linha Aurora) para gerar eletricidade e calor "
            "para data centers, indústrias e bases militares. Seu modelo é construir, ser dona e operar as usinas, vendendo "
            "a energia por contratos de longo prazo, em vez de vender os reatores. Também trabalha com reciclagem de "
            "combustível nuclear e produção de radioisótopos. A empresa ainda está em fase pré-operacional, sem receita "
            "relevante, à espera das licenças da NRC para a primeira usina.",
    "tln": "A Talen Energy é uma produtora independente de energia que opera usinas nucleares e a gás natural, "
           "principalmente na região PJM, no Leste dos Estados Unidos. Seu principal ativo é a usina nuclear de Susquehanna, "
           "na Pensilvânia, que tem um contrato de longo prazo de fornecimento de energia para data centers da Amazon (AWS). "
           "A receita vem da venda de energia e de capacidade no mercado atacadista e de contratos bilaterais.",
    "vst": "A Vistra é uma das maiores empresas de energia dos Estados Unidos, com geração e varejo integrados. Tem uma grande "
           "frota de usinas a gás natural, nucleares (que cresceram com a compra da Energy Harbor) e a carvão, além de "
           "projetos solares e de baterias. No varejo, vende eletricidade para milhões de clientes residenciais e "
           "comerciais, principalmente no Texas, com marcas como TXU Energy.",
    "amat": "A Applied Materials é a maior fabricante de equipamentos para a produção de semicondutores do mundo. Suas "
            "máquinas fazem etapas como deposição de materiais, corrosão (etch), implantação de íons, planarização (CMP) e "
            "inspeção nas fábricas de chips de clientes como TSMC, Samsung e Intel. Também fabrica equipamentos para "
            "displays e presta serviços, peças e atualizações para a base instalada de máquinas.",
    "klac": "A KLA é líder mundial em equipamentos de inspeção e metrologia para a fabricação de semicondutores, que medem e "
            "encontram defeitos nos wafers durante a produção para aumentar o rendimento (yield) das fábricas. Tem "
            "participação dominante nesse nicho e também vende equipamentos para encapsulamento de chips e placas de "
            "circuito. Uma parte relevante da receita vem de serviços para a base instalada.",
    "lrcx": "A Lam Research fabrica equipamentos para a produção de semicondutores e é líder em corrosão (etch) e forte em "
            "deposição de materiais, etapas essenciais para chips de memória (NAND e DRAM) e para lógica avançada. Seus "
            "principais clientes são fabricantes como Samsung, TSMC, Micron e SK Hynix. Uma parte relevante da receita vem do "
            "segmento de serviços e peças para a base instalada de equipamentos.",
    "bwxt": "A BWX Technologies fabrica reatores nucleares e componentes nucleares para a Marinha dos EUA, sendo a única "
            "fornecedora dos reatores que equipam submarinos e porta-aviões nucleares americanos. Também produz combustível "
            "nuclear, opera instalações do Departamento de Energia e fornece componentes e serviços para usinas nucleares "
            "civis, além de isótopos para medicina. A maior parte da receita vem de contratos de longo prazo com o governo "
            "americano.",
    "be": "A Bloom Energy fabrica e instala servidores de energia baseados em células a combustível de óxido sólido (SOFC), "
          "que geram eletricidade no próprio local do cliente a partir de gás natural, biogás ou hidrogênio, sem combustão. "
          "Vende para data centers, indústrias, hospitais, varejistas e concessionárias, e ganhou destaque como fonte de "
          "energia rápida de instalar para data centers de IA, com acordos com empresas como Oracle, AEP e Brookfield. Também "
          "desenvolve eletrolisadores para produzir hidrogênio. A receita vem da venda e instalação dos sistemas, de "
          "contratos de serviço e manutenção de longo prazo e da venda de energia.",
    "gev": "A GE Vernova, separada da General Electric em 2024, fabrica equipamentos para geração e transmissão de energia. "
           "Seu maior negócio são as turbinas a gás e os serviços para usinas; também produz turbinas eólicas (em terra e no "
           "mar), equipamentos de rede elétrica (transformadores, subestações e softwares de controle) e pequenos reatores "
           "nucleares. Uma grande parte da receita e do lucro vem de contratos de serviço para a base instalada de turbinas.",
    "amd": "A AMD (Advanced Micro Devices) projeta processadores e placas de vídeo sem fábrica própria (modelo fabless; a "
           "fabricação é da TSMC). Vende CPUs Ryzen para PCs e EPYC para servidores, GPUs Radeon e aceleradores Instinct para "
           "inteligência artificial em data centers, além de chips customizados para consoles (PlayStation e Xbox) e chips "
           "programáveis (FPGAs, vindos da compra da Xilinx). Concorre com a Intel em CPUs e com a Nvidia em GPUs.",
    "avgo": "A Broadcom é uma das maiores empresas de semicondutores e de software de infraestrutura do mundo. Em chips, vende "
            "aceleradores de IA customizados (ASICs) para grandes empresas de tecnologia, chips de rede para data centers, "
            "componentes de radiofrequência para smartphones (como os da Apple) e chips de banda larga e armazenamento. Em "
            "software, oferece produtos para empresas, com destaque para a VMware, comprada em 2023, além de CA e Symantec.",
    "intc": "A Intel projeta e fabrica processadores, sendo líder histórica em CPUs para PCs (linha Core) e servidores (linha "
            "Xeon). Diferente da maioria das concorrentes, tem fábricas próprias e vem investindo pesado para recuperar a "
            "liderança tecnológica de fabricação e oferecer fabricação para outras empresas (Intel Foundry). Também tem "
            "participação na Mobileye (chips para carros autônomos) e na Altera (chips programáveis).",
    "mrvl": "A Marvell Technology projeta chips sem fábrica própria (modelo fabless) para infraestrutura de dados. Seu maior "
            "negócio é o de data centers: chips ópticos e eletro-ópticos que conectam servidores e aceleradores de IA, "
            "chips customizados (ASICs) para grandes empresas de nuvem e controladores de armazenamento. Também vende chips "
            "para redes de telecomunicações, equipamentos corporativos e automóveis.",
    "mu": "A Micron é uma das três maiores fabricantes de memória do mundo, ao lado da Samsung e da SK Hynix, e a única grande "
          "fabricante americana. Produz memória DRAM (incluindo HBM, usada em aceleradores de IA) e memória NAND flash, "
          "vendidas para data centers, PCs, smartphones, carros e indústria. Por ser um mercado de commodity, a receita e as "
          "margens oscilam bastante com o ciclo de preços de memória.",
    "nvda": "A Nvidia projeta GPUs (unidades de processamento gráfico) e plataformas de computação acelerada sem fábrica "
            "própria (modelo fabless). É a líder absoluta em chips para treinamento e execução de modelos de inteligência "
            "artificial em data centers, vendendo GPUs, sistemas completos, equipamentos de rede (NVLink, InfiniBand e "
            "Ethernet) e a plataforma de software CUDA. Também vende placas de vídeo GeForce para games e chips para "
            "automóveis e robótica.",
    "qcom": "A Qualcomm projeta chips sem fábrica própria (modelo fabless), sendo líder em processadores e modems para "
            "smartphones (linha Snapdragon). Além da venda de chips (QCT), tem um negócio muito lucrativo de licenciamento "
            "de patentes de tecnologias de comunicação sem fio, como 4G e 5G (QTL), cobrado de quase todos os fabricantes "
            "de celular. Vem diversificando para chips de automóveis, PCs, internet das coisas e data centers.",
    "net": "A Cloudflare opera uma das maiores redes globais de internet, com data centers em centenas de cidades, e vende "
           "serviços na nuvem que deixam sites e aplicativos mais rápidos e seguros. Seus produtos incluem rede de "
           "distribuição de conteúdo (CDN), proteção contra ataques DDoS, firewall de aplicações, segurança de acesso para "
           "empresas (Zero Trust) e uma plataforma para desenvolvedores rodarem código e IA na borda da rede. A receita vem "
           "de assinaturas.",
    "adbe": "A Adobe desenvolve softwares para criação de conteúdo, documentos digitais e marketing. O segmento Digital "
            "Media, cerca de três quartos da receita, reúne o Creative Cloud (Photoshop, Illustrator, Premiere Pro, "
            "Lightroom e Adobe Express) e o Document Cloud (Acrobat, o leitor e editor de PDF, e o Acrobat Sign, de "
            "assinatura eletrônica). O segmento Digital Experience vende a empresas ferramentas de análise de clientes, "
            "gestão de conteúdo e automação de marketing. A receita vem quase toda de assinaturas, e a Adobe vem "
            "colocando IA generativa (Firefly) nos seus produtos.",
    "ddog": "A Datadog oferece uma plataforma de monitoramento e segurança na nuvem para equipes de tecnologia. Ela reúne em "
            "um só lugar métricas de infraestrutura, desempenho de aplicações (APM), logs, experiência do usuário e "
            "segurança, permitindo acompanhar e resolver problemas em sistemas na nuvem. A receita vem de assinaturas "
            "cobradas pelo uso, e a empresa cresce vendendo mais produtos para a mesma base de clientes.",
    "pltr": "A Palantir desenvolve softwares de análise e integração de dados e de inteligência artificial para governos e "
            "empresas. Suas plataformas são o Gotham (usado por agências de defesa e inteligência), o Foundry (para "
            "operações de empresas), o AIP (que aplica modelos de IA aos dados e processos do cliente) e o Apollo (para "
            "implantação de software). O governo dos EUA é seu maior cliente, mas o segmento comercial vem crescendo "
            "rápido.",
    "now": "A ServiceNow vende uma plataforma de software na nuvem (Now Platform) que automatiza fluxos de trabalho dentro das "
           "empresas. Começou com gestão de serviços de TI (ITSM) e se expandiu para atendimento ao cliente, recursos "
           "humanos, segurança, finanças e desenvolvimento de aplicações sem código, com agentes de IA integrados. A receita "
           "vem de assinaturas, principalmente de grandes empresas e governos.",
    "amzn": "A Amazon é a maior empresa de comércio eletrônico do mundo e também a maior provedora de computação em nuvem, "
            "pela AWS (Amazon Web Services), que gera a maior parte do lucro operacional. Além das vendas próprias, cobra "
            "comissões e serviços de logística de vendedores terceiros e tem um negócio de publicidade em rápido "
            "crescimento. Também oferece a assinatura Prime (frete, vídeo e música) e tem lojas físicas, como a Whole Foods.",
    "aapl": "A Apple projeta e vende aparelhos eletrônicos de consumo, com destaque para o iPhone, que gera cerca de metade da "
            "receita, além de Mac, iPad, Apple Watch, AirPods e Vision Pro. O segmento de serviços (App Store, iCloud, "
            "Apple Music, Apple TV+, Apple Pay e o acordo do Google como buscador padrão) cresce mais rápido e tem margens "
            "bem maiores. O modelo integra hardware, software próprio (iOS e macOS) e chips próprios.",
    "googl": "A Alphabet é a controladora do Google. A maior parte da receita vem de publicidade na Busca, no YouTube e na "
             "rede de sites parceiros. Também tem o Google Cloud (infraestrutura de nuvem, IA e Workspace), assinaturas e "
             "dispositivos (YouTube Premium, Google One, Android e Pixel) e os chips de IA próprios (TPUs). Em Other Bets ficam "
             "projetos de longo prazo, como a Waymo (carros autônomos).",
    "meta": "A Meta é dona das redes sociais Facebook, Instagram, WhatsApp, Messenger e Threads, usadas por mais de 3 bilhões "
            "de pessoas por dia. Quase toda a receita vem de publicidade nesses aplicativos. Também investe pesado em "
            "inteligência artificial (modelos Llama e assistente Meta AI) e no Reality Labs, que desenvolve óculos de "
            "realidade virtual e aumentada (Quest e óculos Ray-Ban Meta) e ainda dá prejuízo.",
    "msft": "A Microsoft é uma das maiores empresas de software e de nuvem do mundo. Seus negócios são a nuvem Azure, o "
            "Office/Microsoft 365, o Windows, o LinkedIn, o Dynamics (software de gestão) e a área de games (Xbox e "
            "Activision Blizzard). É também a principal parceira e investidora da OpenAI, e vende ferramentas de IA como o "
            "Copilot integradas aos seus produtos. A maior parte da receita é recorrente, vinda de assinaturas e da nuvem.",
    "nflx": "A Netflix é a maior plataforma de streaming de vídeo por assinatura do mundo, com centenas de milhões de "
            "assinantes em mais de 190 países. Produz e licencia séries, filmes, documentários e programas ao vivo, e "
            "também tem jogos. A receita vem principalmente das assinaturas mensais, complementada por um plano mais "
            "barato com anúncios, que fez a publicidade virar uma nova fonte de receita.",
}


def nome_setor(setor: str) -> str:
    return SETORES.get(setor, setor.replace("_", " ").capitalize())


def nome_empresa(pasta: str) -> str:
    return pasta.replace("_", " ").title()


def ticker_do_arquivo(caminho: str | Path) -> str:
    """Extrai o ticker (em minusculas) de arquivos ``<ticker>_indicators.xlsx`` ou ``<ticker>_10k.xlsx``."""
    stem = Path(caminho).stem
    for sufixo in ("_indicators", "_10k", "_10q"):
        if stem.lower().endswith(sufixo):
            return stem[:-len(sufixo)].lower()
    return stem.rsplit("_", 1)[0].lower()


def arquivo_demonstrativo_de(caminho: str | Path, tipo: str) -> Path:
    arquivo = Path(caminho)
    ticker = ticker_do_arquivo(arquivo)
    sufixo = tipo.removeprefix("indicators_")
    return arquivo.with_name(f"{ticker}_{sufixo}.xlsx")


def _mtime_seguro(caminho: Path) -> float:
    try:
        return caminho.stat().st_mtime
    except OSError:
        return 0.0


def _cor_serie(cores: dict, indice: int) -> str:
    serie = cores["serie"]
    return serie[indice % len(serie)]


def _importar_yfinance():
    import yfinance as yf

    yf.cache.set_cache_location(str(Path(tempfile.gettempdir()) / "analise-fundamentalista-yfinance"))
    return yf


def exibir_grafico(fig: go.Figure, *, key: str | None = None) -> None:
    cores_escuro = PALETA["dark"]
    fig.update_layout(
        hoverlabel={
            "bgcolor": cores_escuro["hover_bg"],
            "bordercolor": cores_escuro["hover_borda"],
            "font": {"color": cores_escuro["texto"], "size": 12},
        }
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", theme="streamlit", config=PLOTLY_CONFIG, key=key)


@st.cache_data(show_spinner=False)
def mapear(raiz: str) -> dict[str, dict[str, str]]:
    """Devolve ``{setor: {empresa: caminho}}`` a partir dos arquivos Excel."""
    catalogo: dict[str, dict[str, str]] = {}
    for arquivo in sorted(Path(raiz).glob("*/*/*_indicators.xlsx")):
        setor, empresa = arquivo.parent.parent.name, arquivo.parent.name
        catalogo.setdefault(setor, {})[empresa] = str(arquivo)
    return catalogo


def _chave_coluna(nome: object) -> str:
    return unicodedata.normalize("NFKD", str(nome)).encode("ascii", "ignore").decode().lower().strip()


@st.cache_data(show_spinner=False)
def carregar(caminho: str, aba: str, mtime: float, mtime_dre: float = 0.0) -> pd.DataFrame:  # noqa: ARG001
    """Lê uma aba de indicadores e prepara períodos e nomes internos de colunas."""
    bruto = pd.read_excel(caminho, sheet_name=aba)
    if bruto.empty:
        return pd.DataFrame(columns=["periodo"])
    periodo_bruto = bruto.iloc[:, 0]
    renomear = {c: COLUNAS[_chave_coluna(c)] for c in bruto.columns if _chave_coluna(c) in COLUNAS}
    df = bruto.rename(columns=renomear).copy()
    if aba == "indicators_10k":
        anos = pd.to_numeric(periodo_bruto, errors="coerce").astype("Int64")
        df["periodo"] = anos.astype(str).where(anos.notna())
        df = df.dropna(subset=["periodo"]).sort_values("periodo")
    else:
        datas = pd.to_datetime(periodo_bruto, errors="coerce")
        ticker = ticker_do_arquivo(caminho)
        df["periodo"] = periodo_trimestral(datas, ticker).to_numpy()
        df["_data"] = datas
        df = df.dropna(subset=["periodo", "_data"]).sort_values("_data")
    if "valor_mercado" in df.columns and _acoes_em_milhares(caminho, aba):
        df["valor_mercado"] = pd.to_numeric(df["valor_mercado"], errors="coerce") / 1000
    return df.reset_index(drop=True)


def _acoes_em_milhares(caminho: str, aba: str) -> bool:
    """O notebook grava o valor de mercado como preco x acoes x 1000, na unidade das acoes
    do income statement: com acoes em milhoes o resultado sai em US$ mil (padrao do app);
    com acoes em milhares (ex.: CDNS, KLAC, PLTR) sai em US$. A maior empresa em milhoes
    tem ~25 mil (NVDA) e a menor em milhares ~90 mil (BWXT), dai o corte de 50 mil."""
    demonstrativo = arquivo_demonstrativo_de(caminho, aba)
    try:
        dre = pd.read_excel(demonstrativo, sheet_name="income_statement", index_col=0)
    except (OSError, ValueError):
        return False
    if "Number of Shares - Basic" not in dre.index:
        return False
    acoes = pd.to_numeric(dre.loc[["Number of Shares - Basic"]].iloc[0], errors="coerce")
    return bool(acoes.median() > 50_000)


def escala(df: pd.DataFrame, coluna: str) -> pd.Series:
    return pd.to_numeric(df[coluna], errors="coerce") / METRICAS[coluna].divisor


@st.cache_data(show_spinner=False)
def carregar_receita(caminho: str, tipo: str, mtime: float) -> pd.DataFrame:  # noqa: ARG001
    """Carrega a receita do demonstrativo e a associa aos períodos dos indicadores."""
    demonstrativo = pd.read_excel(caminho, sheet_name="income_statement", index_col=0)
    linha_receita = next(
        (indice for indice in demonstrativo.index
         if _chave_coluna(indice) in {"revenue", "revenues", "net revenue", "net revenues"}),
        None,
    )
    if linha_receita is None:
        return pd.DataFrame(columns=["periodo", "receita"])
    valores_receita = demonstrativo.loc[linha_receita]
    if isinstance(valores_receita, pd.DataFrame):
        valores_receita = valores_receita.iloc[0]
    receita = pd.to_numeric(valores_receita, errors="coerce")
    datas = pd.to_datetime(receita.index, errors="coerce")
    if tipo == "indicators_10k":
        anos = datas.year.astype("Int64")
        periodos = anos.astype(str).where(anos.notna())
    else:
        periodos = periodo_trimestral(datas, ticker_do_arquivo(caminho)).to_numpy()
    return pd.DataFrame({"periodo": periodos, "receita": receita.to_numpy()}).dropna(subset=["periodo", "receita"])


# Prazo maximo de entrega a SEC (large accelerated filers), em dias apos o fim do periodo.
PRAZO_ENTREGA = {"indicators_10k": 60, "indicators_10q": 40}


def _linha_demonstrativo(demonstrativo: pd.DataFrame, *nomes: str) -> pd.Series | None:
    """Primeira linha encontrada (pelo nome normalizado) convertida para numero."""
    chaves = {_chave_coluna(indice): indice for indice in demonstrativo.index}
    nome = next((chaves[n] for n in nomes if n in chaves), None)
    if nome is None:
        return None
    valores = demonstrativo.loc[nome]
    if isinstance(valores, pd.DataFrame):          # linha repetida: fica com a primeira
        valores = valores.iloc[0]
    return pd.to_numeric(valores, errors="coerce")


@st.cache_data(show_spinner=False)
def carregar_lpa(caminho: str, tipo: str, mtime: float) -> pd.DataFrame:  # noqa: ARG001
    """LPA do demonstrativo de resultados, como publicado (sem ajuste de desdobramento).

    Usa o LPA diluido e cai para o basico quando o diluido falta ou vem 0,00 com basico
    diferente de zero. ``escala`` compara o LPA com lucro / acoes da mesma linha
    (normalizado pela mediana do arquivo): ~1 quando os dois vieram do mesmo relatorio,
    ~1/razao quando o LPA ja foi reapresentado depois de um desdobramento.
    """
    vazio = pd.DataFrame(columns=["periodo", "data_fim", "lpa", "escala"])
    demonstrativo = pd.read_excel(caminho, sheet_name="income_statement", index_col=0)
    diluido = _linha_demonstrativo(demonstrativo, "earnings per share, diluted")
    basico = _linha_demonstrativo(demonstrativo, "earnings per share, basic")
    if diluido is None and basico is None:
        return vazio
    if diluido is None:
        lpa = basico
    elif basico is None:
        lpa = diluido
    else:
        lpa = diluido.where(diluido.notna() & ~((diluido == 0) & (basico != 0)), basico)

    lucro = _linha_demonstrativo(demonstrativo, "net income")
    acoes = _linha_demonstrativo(demonstrativo, "number of shares - diluted", "number of shares - basic")
    if lucro is not None and acoes is not None:
        relacao = (lpa / (lucro / acoes)).where((lpa.abs() > 0.02) & (lucro != 0) & (acoes > 0))
        escala_lpa = relacao / relacao.median()
    else:
        escala_lpa = pd.Series(np.nan, index=lpa.index)

    datas = pd.to_datetime(lpa.index, errors="coerce")
    if tipo == "indicators_10k":
        anos = datas.year.astype("Int64")
        periodos = anos.astype(str).where(anos.notna())
    else:
        periodos = periodo_trimestral(datas, ticker_do_arquivo(caminho)).to_numpy()
    df = pd.DataFrame({"periodo": periodos, "data_fim": datas, "lpa": lpa.to_numpy(),
                       "escala": escala_lpa.reindex(lpa.index).to_numpy()})
    return df.dropna(subset=["periodo", "data_fim", "lpa"]).sort_values("data_fim").drop_duplicates("periodo", keep="last")


@st.cache_data(ttl=86400, show_spinner=False)
def carregar_desdobramentos(ticker: str) -> pd.Series | None:
    """Historico de desdobramentos do Yahoo (razao novas/antigas acoes); None se falhar."""
    yf = _importar_yfinance()
    try:
        desdobramentos = yf.Ticker(ticker).splits
    except (KeyError, RequestsError, ValueError, YFException):
        return None
    if desdobramentos.empty:
        return pd.Series(dtype=float)
    desdobramentos.index = pd.DatetimeIndex(desdobramentos.index).tz_localize(None)
    return desdobramentos[desdobramentos > 0]


def ajustar_desdobramentos(lpa: pd.DataFrame, desdobramentos: pd.Series, tipo: str) -> pd.Series:
    """Divide o LPA publicado antes de cada desdobramento pela razao do desdobramento.

    O relatorio ja vem ajustado quando e entregue depois do desdobramento, mesmo que o
    periodo tenha terminado antes. Como os arquivos nao trazem a data de entrega, um
    periodo so conta como publicado antes se terminou mais que o prazo legal da SEC
    antes do desdobramento. Linhas cujo LPA ja foi reapresentado por um relatorio
    posterior (``escala`` ~ 1/razao acumulada) nao sao divididas de novo.
    """
    prazo = pd.Timedelta(days=PRAZO_ENTREGA[tipo])
    ordenados = sorted(desdobramentos.items())
    ajustado = []
    for linha in lpa.itertuples():
        razoes = [razao for data, razao in ordenados if linha.data_fim + prazo < data]
        acumulados = np.cumprod([1.0, *razoes])
        ja_aplicado = 1.0
        if pd.notna(linha.escala) and linha.escala > 0:
            distancias = np.abs(np.log(linha.escala * acumulados))
            if distancias.min() < np.log(1.25):
                ja_aplicado = acumulados[distancias.argmin()]
        ajustado.append(linha.lpa / (acumulados[-1] / ja_aplicado))
    return pd.Series(ajustado, index=lpa.index, dtype=float)


def numero(valor: float) -> str:
    if valor is None or pd.isna(valor):
        return "—"
    return f"{valor:,.2f}"


def fmt(valor: float, tipo: str) -> str:
    texto = numero(valor)
    if texto == "—":
        return texto
    return {"usd_bi": f"US$ {texto} bi", "pct": f"{texto}%", "pct_decimal": f"{texto}%", "x": f"{texto}x", "usd": f"US$ {texto}", "dias": f"{texto} dias"}[tipo]


def _layout(fig: go.Figure, cores: dict, titulo: str, unidade: str, n_series: int) -> go.Figure:
    margem_inferior = 58 if n_series >= 2 else 16
    fig.update_layout(
        title={'text': titulo, 'font': {'size': 15, 'color': cores["texto"]}, 'x': 0, 'xanchor': "left"},
        height=370,
        margin={'l': 8, 'r': 48, 't': 54, 'b': margem_inferior},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores["texto_2"], 'size': 12},
        hovermode="x unified",
        showlegend=n_series >= 2,
        legend={'orientation': "h", 'yanchor': "top", 'y': -0.2, 'xanchor': "left", 'x': 0,
                'bgcolor': "rgba(0,0,0,0)", 'font': {'color': cores["texto_2"]}},
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=cores["grade"], tickcolor=cores["grade"], ticks="outside", type="category")
    fig.update_yaxes(showgrid=True, gridcolor=cores["grade"], zeroline=True, zerolinecolor=cores["grade"], zerolinewidth=1,
                     title={'text': unidade, 'font': {'size': 11, 'color': cores["texto_2"]}})
    return fig


def linhas(df: pd.DataFrame, colunas: list[str], titulo: str, cores: dict) -> go.Figure:
    fig = go.Figure()
    for i, coluna in enumerate(colunas):
        metrica, valores = METRICAS[coluna], escala(df, coluna)
        cor = _cor_serie(cores, i)
        fig.add_trace(go.Scatter(x=df["periodo"], y=valores, name=metrica.label, mode="lines+markers",
                                 line={'color': cor, 'width': 2.2}, marker={'size': 7, 'color': cor},
                                 hovertemplate=f"{metrica.label}: %{{customdata}}<extra></extra>",
                                 customdata=[fmt(v, metrica.tipo) for v in valores]))
    return _layout(fig, cores, titulo, METRICAS[colunas[0]].unidade, len(colunas))


def linhas_com_referencia_zero(df: pd.DataFrame, colunas: list[str], titulo: str, cores: dict) -> go.Figure:
    """Desenha linhas de indicadores e destaca o nível zero."""
    fig = linhas(df, colunas, titulo, cores)
    fig.add_hline(y=0, line={"color": cores["negativo"], "width": 1.5, "dash": "dot"})
    return fig


def barras(df: pd.DataFrame, colunas: list[str], titulo: str, cores: dict) -> go.Figure:
    fig, uma_serie = go.Figure(), len(colunas) == 1
    for i, coluna in enumerate(colunas):
        metrica, valores = METRICAS[coluna], escala(df, coluna)
        cor = [cores["positivo"] if v >= 0 else cores["negativo"] for v in valores.fillna(0)] if uma_serie else _cor_serie(cores, i)
        fig.add_trace(go.Bar(x=df["periodo"], y=valores, name=metrica.label, marker={'color': cor, 'line': {'width': 0}},
                             text=[numero(v) for v in valores] if uma_serie and len(df) <= 12 else None, textposition="outside", cliponaxis=False,
                             hovertemplate=f"{metrica.label}: %{{customdata}}<extra></extra>", customdata=[fmt(v, metrica.tipo) for v in valores]))
    fig.update_layout(barmode="group")
    return _layout(fig, cores, titulo, METRICAS[colunas[0]].unidade, len(colunas))


def receita_dso(df: pd.DataFrame, receita: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Compara receita e prazo médio de recebimento, preservando as unidades de cada série."""
    dados = df[["periodo", "dso"]].merge(receita, on="periodo", how="inner")
    if dados.empty:
        return None
    valores_receita = dados["receita"] / MILHAO_PARA_BILHAO
    valores_dso = pd.to_numeric(dados["dso"], errors="coerce")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=dados["periodo"], y=valores_receita, name="Receita", marker={"color": cores["serie"][0]},
        hovertemplate="Receita: US$ %{y:,.2f} bi<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=dados["periodo"], y=valores_dso, name="DSO", mode="lines+markers",
        line={"color": cores["serie"][1], "width": 2.2}, marker={"size": 7, "color": cores["serie"][1]},
        hovertemplate="DSO: %{y:,.2f} dias<extra></extra>",
    ), secondary_y=True)
    _layout(fig, cores, "Receita e DSO (contas a receber)", "US$ bi", 2)
    fig.update_yaxes(title_text="US$ bi", secondary_y=False)
    fig.update_yaxes(title_text="dias", secondary_y=True, showgrid=False)
    return fig


def bloco(df: pd.DataFrame, cores: dict, graficos: list, *, prefixo_chave: str = "") -> None:
    graficos = [g for g in graficos if g[1]]
    if not graficos:
        st.info("Nenhum indicador desta seção está disponível neste arquivo.")
        return
    for inicio in range(0, len(graficos), 2):
        par = graficos[inicio:inicio + 2]
        colunas_st = st.columns(2) if len(par) == 2 else [st.container()]
        for coluna_st, (desenhar, colunas, titulo) in zip(colunas_st, par):
            with coluna_st:
                with st.container(border=True):
                    exibir_grafico(desenhar(df, colunas, titulo, cores), key=f"{prefixo_chave}{titulo}")


def periodos_do_catalogo(catalogo: dict, tipo: str, setores: list[str]) -> list[str]:
    periodos: set[str] = set()
    for setor in setores:
        for caminho in catalogo.get(setor, {}).values():
            arquivo = Path(caminho)
            try:
                df = carregar(caminho, tipo, _mtime_seguro(arquivo), _mtime_seguro(arquivo_demonstrativo_de(arquivo, tipo)))
            except (ValueError, OSError):
                continue
            periodos.update(df["periodo"].dropna())
    return sorted(periodos, reverse=True)


def comparativo(catalogo: dict, tipo: str, setores: list[str], periodo: str | None) -> pd.DataFrame:
    registros = []
    for setor in setores:
        for empresa, caminho in sorted(catalogo.get(setor, {}).items()):
            arquivo = Path(caminho)
            try:
                df = carregar(caminho, tipo, _mtime_seguro(arquivo), _mtime_seguro(arquivo_demonstrativo_de(arquivo, tipo)))
            except (ValueError, OSError):
                continue
            recorte = df if periodo is None else df[df["periodo"] == periodo]
            if recorte.empty:
                continue
            linha = recorte.iloc[-1]
            registro = {"Empresa": nome_empresa(empresa), "Setor": nome_setor(setor), "Período": linha["periodo"]}
            for coluna in RANKING:
                registro[coluna] = escala(recorte, coluna).iloc[-1] if coluna in df.columns else float("nan")
            registros.append(registro)
    return pd.DataFrame(registros, columns=["Empresa", "Setor", "Período", *RANKING])


def ranking_barras(dados: pd.DataFrame, coluna: str, cores: dict, destaque: str) -> go.Figure:
    metrica = METRICAS[coluna]
    # Valores fora do ranking ficam no fim, com uma barra cinza curta e um rotulo:
    # P/L e EV/EBITDA zero, negativo (prejuizo) ou ausente; margens negativas.
    excluidas, rotulo, explicacao = dados.iloc[0:0], "", ""
    if coluna in SO_POSITIVOS:
        valido = dados[coluna] > 0
        excluidas = dados[~valido].sort_values("Empresa")
        serie = dados[valido].copy()
        rotulo, explicacao = "prejuízo / n.d.", "não calculado (prejuízo ou dado ausente)"
    elif coluna in MARGENS:
        serie = dados.dropna(subset=[coluna])
        excluidas = serie[serie[coluna] < 0].sort_values(coluna, ascending=False)
        serie = serie[serie[coluna] >= 0].copy()
        rotulo, explicacao = "margem negativa", "margem negativa"
    else:
        serie = dados.dropna(subset=[coluna]).copy()
    serie = serie.sort_values(coluna, ascending=RANKING[coluna] == "menor")
    sentido = "menor é melhor" if RANKING[coluna] == "menor" else "maior é melhor"
    fig = go.Figure(go.Bar(x=serie[coluna], y=serie["Empresa"], orientation="h",
                           marker={'color': [cores["serie"][0] if empresa == destaque else cores["neutro"] for empresa in serie["Empresa"]]},
                           text=[numero(v) for v in serie[coluna]], textposition="outside", cliponaxis=False,
                           customdata=serie[["Setor", "Período"]].values,
                           hovertemplate=f"<b>%{{y}}</b><br>{metrica.label}: %{{text}}<br>%{{customdata[0]}} · %{{customdata[1]}}<extra></extra>"))
    if not excluidas.empty:
        comprimento = serie[coluna].max() * 0.06 if not serie.empty and serie[coluna].max() > 0 else 1
        # Nas margens o valor real vai junto no hover; em P/L e EV/EBITDA ele nao tem significado.
        valores = [f" ({numero(v)})" if coluna in MARGENS else "" for v in excluidas[coluna]]
        fig.add_trace(go.Bar(x=[comprimento] * len(excluidas), y=excluidas["Empresa"], orientation="h",
                             marker={'color': [cores["serie"][0] if empresa == destaque else cores["neutro"] for empresa in excluidas["Empresa"]],
                                     'opacity': 0.35, 'line': {'width': 0}},
                             text=[rotulo] * len(excluidas), textposition="outside", cliponaxis=False,
                             textfont={'color': cores["texto_2"]},
                             customdata=np.column_stack([excluidas[["Setor", "Período"]].values, valores]),
                             hovertemplate=(f"<b>%{{y}}</b><br>{metrica.label}: {explicacao}%{{customdata[2]}}"
                                            "<br>%{customdata[0]} · %{customdata[1]}<extra></extra>")))
    total = len(serie) + len(excluidas)
    fig.update_layout(title={'text': f"{metrica.label} · {sentido}", 'font': {'size': 15, 'color': cores["texto"]}, 'x': 0, 'xanchor': "left"},
                      height=max(260, 26 * total + 90), margin={'l': 8, 'r': 64, 't': 52, 'b': 8}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={'color': cores["texto_2"], 'size': 12}, showlegend=False, bargap=0.3)
    fig.update_xaxes(showgrid=True, gridcolor=cores["grade"], zeroline=True, zerolinecolor=cores["grade"], title=metrica.unidade)
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False,
                     categoryorder="array", categoryarray=[*serie["Empresa"], *excluidas["Empresa"]])
    return fig


# ---------------------------------------------------------------------------
# Valuation e preco de mercado
# ---------------------------------------------------------------------------
def arquivo_valuation_mais_recente(setor: str, empresa: str) -> Path | None:
    """Localiza o Excel mais recente em ``<setor>/<empresa>``.

    A convencao de nome e o prefixo MMYYYY. Arquivos fora dela (por exemplo
    ``DCF_PLTR_2026.xlsx``) entram pela data de modificacao, com prioridade menor
    que a dos nomeados pela convencao.
    """
    pasta = Path(RAIZ_VALUATIONS) / setor / empresa
    candidatos = []
    for arquivo in pasta.glob("*.xlsx"):
        if arquivo.name.startswith("~$"):          # arquivo temporario do Excel aberto
            continue
        try:
            data, pela_convencao = datetime.strptime(arquivo.name[:6], "%m%Y"), True  # noqa: DTZ007
        except ValueError:
            data, pela_convencao = datetime.fromtimestamp(arquivo.stat().st_mtime), False  # noqa: DTZ006
        candidatos.append((pela_convencao, data, arquivo.name, arquivo))
    return max(candidatos, default=(None, None, None, None))[3]


def _numero_da_celula(valor: object) -> float | None:
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    return numero if pd.notna(numero) else None


def _valor_valuation(caminho: Path) -> ResultadoValuation | None:
    """Lê o preço-alvo nos layouts de valuation disponíveis e informa a aba de origem."""
    livro = openpyxl.load_workbook(caminho, read_only=True, data_only=True)
    try:
        identificadores = [caminho.parent.name.casefold(), *caminho.stem.casefold().split("_")]
        celula_03_dcf = next((CELULAS_03_DCF[identificador] for identificador in identificadores
                              if identificador in CELULAS_03_DCF), None)
        if celula_03_dcf and "03_DCF" in livro.sheetnames:
            valor_03_dcf = _numero_da_celula(livro["03_DCF"][celula_03_dcf].value)
            if valor_03_dcf is not None:
                return ResultadoValuation(valor_03_dcf, "03_DCF")

        if "Valuation output" not in livro.sheetnames:
            return None
        aba = livro["Valuation output"]

        # Layout padrao dos modelos de valuation existentes.
        valor_b33 = _numero_da_celula(aba["B33"].value)
        if valor_b33 is not None:
            return ResultadoValuation(valor_b33, "Valuation output")

        # O modelo da NVIDIA separa os fluxos de caixa por negocio. Nele, B33 e o
        # valor presente do segmento de IA; o valuation por acao fica na linha
        # identificada como "Estimated value /share" (atualmente B52).
        for rotulo, valor in aba.iter_rows(min_col=1, max_col=2, values_only=True):
            texto = unicodedata.normalize("NFKD", str(rotulo or "")).encode("ascii", "ignore").decode().lower()
            if "estimated value" in texto and "share" in texto:
                valor_estimado = _numero_da_celula(valor)
                return ResultadoValuation(valor_estimado, "Valuation output") if valor_estimado is not None else None
        return None
    finally:
        livro.close()


def _aguardar_arquivo(caminho: Path, segundos: int = 12) -> bool:
    limite = time.monotonic() + segundos
    while time.monotonic() < limite:
        if caminho.is_file() and caminho.stat().st_size > 0:
            return True
        time.sleep(0.25)
    return False


def _recalcular_b33(caminho: Path) -> ResultadoValuation | None:
    """Recalcula uma copia do workbook no LibreOffice, sem tocar no arquivo fonte."""
    executavel = shutil.which("soffice")
    if not executavel:
        padrao = Path(r"C:\Program Files\LibreOffice\program\soffice.exe")
        executavel = str(padrao) if padrao.is_file() else None
    if not executavel:
        return None

    # O LibreOffice nao consegue gravar no diretorio de permissoes restritas criado
    # por TemporaryDirectory no Windows. Este cache herda as permissoes do Temp.
    temp = Path(tempfile.gettempdir()) / "analise-fundamentalista-valuation" / f"{caminho.stem}-{caminho.stat().st_mtime_ns}"
    temp.mkdir(parents=True, exist_ok=True)
    ods = temp / f"{caminho.stem}.ods"
    xlsx = temp / f"{caminho.stem}.xlsx"
    if xlsx.is_file():
        return _valor_valuation(xlsx)

    for origem, destino, perfil in ((caminho, ods, f"perfil-ods-{time.time_ns()}"), (ods, xlsx, f"perfil-xlsx-{time.time_ns()}")):
        perfil_uri = "file:///" + str(temp / perfil).replace("\\", "/")
        formato = "ods" if destino.suffix == ".ods" else "xlsx"
        try:
            subprocess.run(
                [executavel, f"-env:UserInstallation={perfil_uri}", "--headless", "--convert-to", formato,
                 "--outdir", str(temp), str(origem)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if not _aguardar_arquivo(destino):
            return None
    return _valor_valuation(xlsx)


@st.cache_data(show_spinner=False)
def carregar_valuation(caminho: str, mtime: float) -> ResultadoValuation | None:  # noqa: ARG001
    """Lê o valuation por ação; recorre ao LibreOffice se o Excel não tiver resultado salvo."""
    arquivo = Path(caminho)
    resultado = _valor_valuation(arquivo)
    return resultado if resultado is not None else _recalcular_b33(arquivo)


@st.cache_data(ttl=3600, show_spinner=False)
def carregar_ohlc(ticker: str, periodo: str) -> pd.DataFrame:
    """Baixa OHLC diario para o candlestick, com cache local de uma hora."""
    yf = _importar_yfinance()
    colunas = ["Open", "High", "Low", "Close"]
    try:
        dados = yf.download(ticker, period=periodo, interval="1d", auto_adjust=False,
                            multi_level_index=False, progress=False)
    except (KeyError, RequestsError, ValueError, YFException):
        return pd.DataFrame(columns=colunas)
    return dados.dropna(subset=colunas)[colunas] if set(colunas).issubset(dados.columns) else pd.DataFrame(columns=colunas)


@st.cache_data(ttl=3600, show_spinner=False)
def carregar_precos_fechamento(tickers: tuple[str, ...], periodo: str, auto_adjust: bool = True) -> pd.DataFrame:
    """Baixa os fechamentos ajustados dos ativos selecionados em uma unica consulta."""
    if not tickers:
        return pd.DataFrame()
    yf = _importar_yfinance()
    try:
        dados = yf.download(list(tickers), period=periodo, interval="1d", auto_adjust=auto_adjust,
                            multi_level_index=False, progress=False)
    except (KeyError, RequestsError, ValueError, YFException):
        return pd.DataFrame(columns=list(tickers))

    if dados.empty:
        return pd.DataFrame(columns=list(tickers))
    if isinstance(dados.columns, pd.MultiIndex):
        if "Close" in dados.columns.get_level_values(0):
            fechamento = dados["Close"]
        elif "Close" in dados.columns.get_level_values(1):
            fechamento = dados.xs("Close", axis=1, level=1)
        else:
            return pd.DataFrame(columns=list(tickers))
    else:
        if "Close" not in dados.columns:
            return pd.DataFrame(columns=list(tickers))
        fechamento = dados["Close"]

    if isinstance(fechamento, pd.Series):
        fechamento = fechamento.to_frame(name=tickers[0])
    return fechamento.reindex(columns=list(tickers)).dropna(how="all")


def classificar_valuation(preco_fechamento: float, valor_valuation: float | None) -> tuple[float, str]:
    """Calcula Upside/Downside (%) e situação do preço frente ao valuation DCF."""
    if valor_valuation is None or pd.isna(preco_fechamento) or preco_fechamento <= 0:
        return float("nan"), "—"
    upside_downside = (valor_valuation / preco_fechamento - 1) * 100
    if abs(upside_downside) < 1e-6:
        return 0.0, "Em linha"
    if valor_valuation > preco_fechamento:
        return upside_downside, "Subvalorizada"
    return upside_downside, "Sobrevalorizada"


def tabela_dcf_valuation(catalogo: dict) -> pd.DataFrame:
    """Consolida o último fechamento e o DCF mais recente de cada empresa."""
    empresas = [
        (ticker_do_arquivo(caminho).upper(), setor, empresa)
        for setor, empresas_setor in catalogo.items()
        for empresa, caminho in empresas_setor.items()
    ]
    tickers = tuple(ticker for ticker, _, _ in empresas)
    precos = carregar_precos_fechamento(tickers, "5d", auto_adjust=False) if tickers else pd.DataFrame()
    registros = []
    for ticker, setor_empresa, empresa in sorted(empresas):
        preco_fechamento = (
            float(pd.to_numeric(precos[ticker], errors="coerce").dropna().iloc[-1])
            if ticker in precos and precos[ticker].notna().any() else float("nan")
        )
        arquivo_valuation = arquivo_valuation_mais_recente(setor_empresa, empresa)
        resultado_val = (
            carregar_valuation(str(arquivo_valuation), _mtime_seguro(arquivo_valuation))
            if arquivo_valuation is not None else None
        )
        valor_valuation = resultado_val.valor if resultado_val is not None else float("nan")
        upside_downside, status = classificar_valuation(
            preco_fechamento, resultado_val.valor if resultado_val is not None else None
        )
        registros.append({
            "Empresa": nome_empresa(empresa),
            "Setor": nome_setor(setor_empresa),
            "Ticker": ticker,
            "Preço de fechamento": preco_fechamento,
            "Valuation": valor_valuation,
            "Upside/Downside": upside_downside,
            "Status": status,
            "Fonte": arquivo_valuation.name if arquivo_valuation is not None else "—",
        })
    return pd.DataFrame(registros)


def cor_variacao_valuation(valor: float, cores: dict) -> str:
    """Define a cor do texto conforme o sinal da variação para a tabela de DCF."""
    if pd.isna(valor):
        return ""
    if valor > 0:
        return f"color: {cores['verde']}; font-weight: 600"
    if valor < 0:
        return f"color: {cores['negativo']}; font-weight: 600"
    return ""


def grafico_upside_dcf(dados: pd.DataFrame, cores: dict, ticker_destaque: str) -> go.Figure | None:
    """Gráfico horizontal de Upside/Downside (%) para comparação visual das empresas com DCF."""
    validos = dados.dropna(subset=["Upside/Downside"]).sort_values("Upside/Downside", ascending=False)
    if validos.empty:
        return None
    cores_barras = [
        cores["verde"] if valor >= 0 else cores["negativo"]
        for valor in validos["Upside/Downside"]
    ]
    bordas = [
        cores["texto"] if ticker == ticker_destaque else "rgba(0,0,0,0)"
        for ticker in validos["Ticker"]
    ]
    larguras_borda = [2 if ticker == ticker_destaque else 0 for ticker in validos["Ticker"]]
    rotulos_y = [f"{row.Empresa} ({row.Ticker})" for row in validos.itertuples()]
    fig = go.Figure(go.Bar(
        x=validos["Upside/Downside"],
        y=rotulos_y,
        orientation="h",
        marker={"color": cores_barras, "line": {"color": bordas, "width": larguras_borda}},
        text=[f"{v:+.1f}%" for v in validos["Upside/Downside"]],
        textposition="outside",
        cliponaxis=False,
        customdata=np.column_stack([
            validos["Setor"],
            [f"US$ {v:,.2f}" for v in validos["Preço de fechamento"]],
            [f"US$ {v:,.2f}" for v in validos["Valuation"]],
            validos["Status"],
        ]),
        hovertemplate=(
            "<b>%{y}</b><br>Upside/Downside: %{x:+.2f}% (%{customdata[3]})"
            "<br>Preço: %{customdata[1]} · DCF: %{customdata[2]}"
            "<br>%{customdata[0]}<extra></extra>"
        ),
    ))
    fig.add_vline(x=0, line={"color": cores["grade"], "width": 1.5})
    fig.update_layout(
        title={"text": "Upside / Downside frente ao Valuation DCF", "font": {"size": 15, "color": cores["texto"]},
               "x": 0, "xanchor": "left"},
        height=max(280, 28 * len(validos) + 95),
        margin={"l": 8, "r": 72, "t": 52, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", "color": cores["texto_2"], "size": 12},
        showlegend=False,
        bargap=0.3,
    )
    fig.update_xaxes(showgrid=True, gridcolor=cores["grade"], zeroline=False, title="Upside / Downside (%)")
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    return fig


def linhas_mercado(dados: pd.DataFrame, titulo: str, unidade: str, cores: dict,
                   formato: str = "usd") -> go.Figure:
    """Desenha linhas de mercado com o mesmo estilo dos demais gráficos do painel."""
    fig = go.Figure()
    for indice, ticker in enumerate(dados.columns):
        valores = dados[ticker]
        cor = _cor_serie(cores, indice)
        texto_hover = ([f"{valor:.2%}" if pd.notna(valor) else "—" for valor in valores]
                       if formato == "pct"
                       else [f"US$ {valor:,.2f}" if pd.notna(valor) else "—" for valor in valores])
        fig.add_trace(go.Scatter(
            x=dados.index, y=valores, name=ticker, mode="lines",
            line={'color': cor, 'width': 2},
            hovertemplate=f"<b>{ticker}</b>: %{{customdata}}<extra></extra>",
            customdata=texto_hover,
        ))
    fig = _layout(fig, cores, titulo, unidade, len(dados.columns))
    fig.update_xaxes(type="date")
    if formato == "pct":
        fig.update_yaxes(tickformat=".0%")
    return fig


def grafico_retornos_logaritmicos(precos: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Exibe, por ação, histograma com curva normal e série temporal dos retornos logarítmicos."""
    retornos = np.log(precos / precos.shift(1)).dropna(how="all")
    colunas_validas = [col for col in retornos.columns if retornos[col].dropna().shape[0] >= 2]
    if not colunas_validas:
        return None

    n_linhas = len(colunas_validas)
    altura_plot_linha = 290
    espaco_px = 76
    margem_topo, margem_base = 78, 24
    altura_util = n_linhas * altura_plot_linha + max(0, n_linhas - 1) * espaco_px
    espacamento_vertical = (
        min(espaco_px / altura_util, 0.9 / (n_linhas - 1)) if n_linhas > 1 else 0.0
    )

    titulos = [
        item
        for ticker in colunas_validas
        for item in (f"<b>{ticker}</b> — distribuição", f"<b>{ticker}</b> — série temporal")
    ]
    fig = make_subplots(
        rows=n_linhas,
        cols=2,
        subplot_titles=titulos,
        vertical_spacing=espacamento_vertical,
        horizontal_spacing=0.06,
    )
    for indice, ticker in enumerate(colunas_validas, start=1):
        serie = retornos[ticker].dropna()
        cor = _cor_serie(cores, indice - 1)
        fig.add_trace(
            go.Histogram(
                x=serie,
                nbinsx=150,
                histnorm="probability density",
                marker_color=cor,
                hovertemplate=f"<b>{ticker}</b><br>Retorno log: %{{x:.4f}}<br>Densidade: %{{y:.2f}}<extra></extra>",
            ),
            row=indice,
            col=1,
        )
        if serie.nunique() > 1:
            media, desvio = norm.fit(serie)
            valores_x = np.linspace(serie.min(), serie.max(), 100)
            fig.add_trace(
                go.Scatter(
                    x=valores_x,
                    y=norm.pdf(valores_x, media, desvio),
                    mode="lines",
                    line={"color": cores["negativo"], "width": 1.4},
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=indice,
                col=1,
            )
        fig.add_vline(x=0, line={"color": cores["negativo"], "width": 1, "dash": "dot"}, row=indice, col=1)
        fig.add_trace(
            go.Scatter(
                x=serie.index,
                y=serie,
                mode="lines",
                line={"color": cor, "width": 1.5},
                hovertemplate=f"<b>{ticker}</b><br>%{{x|%d/%m/%Y}}: %{{y:.4f}}<extra></extra>",
                showlegend=False,
            ),
            row=indice,
            col=2,
        )
        fig.add_hline(y=0, line={"color": cores["negativo"], "width": 1, "dash": "dot"}, row=indice, col=2)

    fig.update_annotations(font={"size": 13, "color": cores["texto"]}, yshift=6)
    fig.update_layout(
        title={"text": "Histogramas e série temporal dos retornos logarítmicos",
               "font": {"size": 15, "color": cores["texto"]}, "x": 0, "xanchor": "left"},
        height=max(420, altura_util + margem_topo + margem_base),
        margin={"l": 8, "r": 24, "t": margem_topo, "b": margem_base},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
              "color": cores["texto_2"], "size": 12},
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor=cores["grade"], tickcolor=cores["grade"], ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor=cores["grade"], zeroline=False)
    return fig


def coeficiente_hurst(serie: pd.Series) -> float:
    """Calcula o expoente de Hurst usando a funcao comum do modulo dos EUA."""
    try:
        from funcoes_eua import hurst_exponent
    except ModuleNotFoundError:
        from analise_eua.funcoes_eua import hurst_exponent

    valores = serie.dropna().to_numpy(dtype=float)
    max_lag = min(100, len(valores) // 2)
    if max_lag < 3:
        return float("nan")
    try:
        resultado = hurst_exponent(valores, max_lag)
        return float(resultado) if np.isfinite(resultado) else float("nan")
    except (ValueError, TypeError, FloatingPointError):
        return float("nan")


def tabela_risco_retorno(precos: pd.DataFrame, preco_mercado: pd.Series,
                          alpha: float = 0.05) -> pd.DataFrame:
    """Calcula indicadores diarios de risco e retorno para cada ativo selecionado."""
    retorno_mercado = preco_mercado.dropna().pct_change().dropna()
    registros = []
    for ticker in precos.columns:
        serie = precos[ticker].dropna()
        retornos = serie.pct_change().dropna()
        alinhados = pd.concat([retornos.rename("ativo"), retorno_mercado.rename("mercado")], axis=1).dropna()
        variancia_mercado = alinhados["mercado"].var()
        beta = (alinhados["ativo"].cov(alinhados["mercado"]) / variancia_mercado
                if len(alinhados) > 1 and variancia_mercado else float("nan"))

        anos = (serie.index[-1] - serie.index[0]).days / 365.25 if len(serie) > 1 else 0
        cagr = (
            (serie.iloc[-1] / serie.iloc[0]) ** (1 / anos) - 1
            if anos > 0 and serie.iloc[0] > 0 and serie.iloc[-1] > 0
            else float("nan")
        )
        maior_drawdown = (serie / serie.cummax() - 1).min() if not serie.empty else float("nan")
        hurst = coeficiente_hurst(serie)
        var = retornos.quantile(alpha) if not retornos.empty else float("nan")
        cvar = retornos[retornos <= var].mean() if pd.notna(var) else float("nan")

        var_t, cvar_t = float("nan"), float("nan")
        if len(retornos) >= 10:
            try:
                graus_liberdade, loc, escala_t = student_t.fit(retornos)
                quantil_t = student_t.ppf(alpha, graus_liberdade)
                var_t = loc + escala_t * quantil_t
                if graus_liberdade > 1:
                    cvar_t = (loc - escala_t * (graus_liberdade + quantil_t ** 2)
                              * student_t.pdf(quantil_t, graus_liberdade) / (alpha * (graus_liberdade - 1)))
            except (ValueError, RuntimeError, FloatingPointError):
                var_t, cvar_t = float("nan"), float("nan")

        registros.append({
            "Ação": ticker,
            "Beta": beta,
            "Hurst": hurst,
            "CAGR": cagr * 100,
            "Maior drawdown": maior_drawdown * 100,
            "VaR": var * 100,
            "CVaR": cvar * 100,
            "VaR (student-t)": var_t * 100,
            "CVaR (student-t)": cvar_t * 100,
        })
    return pd.DataFrame(registros)


def heatmap_retornos_anuais(precos: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Mostra o retorno de cada ano-calendario em uma matriz de acoes e anos."""
    fechamentos_anuais = precos.resample("YE").last()
    retornos_anuais = (fechamentos_anuais.pct_change(fill_method=None).iloc[1:] * 100).dropna(how="all")
    if retornos_anuais.empty:
        return None

    matriz = retornos_anuais.T
    anos = [str(data.year) for data in matriz.columns]
    texto = [[f"{valor:.1f}%" if pd.notna(valor) else "" for valor in linha] for linha in matriz.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=matriz.to_numpy(), x=anos, y=matriz.index, text=texto, texttemplate="%{text}",
        colorscale=[[0, cores["negativo"]], [0.5, cores["grade"]], [1, cores["positivo"]]],
        zmid=0, colorbar={'title': "%"},
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title={'text': "Heatmap dos retornos anuais", 'font': {'size': 15, 'color': cores["texto"]}, 'x': 0, 'xanchor': "left"},
        height=max(260, 44 * len(matriz) + 145), margin={'l': 8, 'r': 64, 't': 56, 'b': 16},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores["texto_2"], 'size': 12},
    )
    fig.update_xaxes(side="bottom", type="category")
    fig.update_yaxes(type="category", autorange="reversed")
    return fig


def heatmap_correlacao(precos: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Mostra a correlacao dos retornos diarios entre as acoes selecionadas."""
    correlacao = precos.pct_change(fill_method=None).corr().dropna(how="all").dropna(how="all", axis=1)
    if correlacao.empty:
        return None

    texto = [[f"{valor:.2f}" if pd.notna(valor) else "" for valor in linha] for linha in correlacao.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=correlacao.to_numpy(), x=correlacao.columns, y=correlacao.index, text=texto, texttemplate="%{text}",
        colorscale=[[0, cores["negativo"]], [0.5, cores["grade"]], [1, cores["positivo"]]],
        zmin=-1, zmax=1, zmid=0, colorbar={'title': "Correlação"},
        hovertemplate="<b>%{y} × %{x}</b><br>Correlação: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        title={'text': "Heatmap de correlação", 'font': {'size': 15, 'color': cores["texto"]}, 'x': 0, 'xanchor': "left"},
        height=max(300, 48 * len(correlacao) + 145), margin={'l': 8, 'r': 86, 't': 56, 'b': 16},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores["texto_2"], 'size': 12},
    )
    fig.update_xaxes(side="bottom", type="category")
    fig.update_yaxes(type="category", autorange="reversed")
    return fig


def grafico_risco_retorno(precos: pd.DataFrame, tabela: pd.DataFrame, cores: dict) -> go.Figure:
    """Relaciona volatilidade anualizada e CAGR das acoes selecionadas."""
    volatilidade = precos.pct_change(fill_method=None).std() * (252 ** 0.5) * 100
    dados = pd.DataFrame({
        "Ação": tabela.iloc[:, 0],
        "Volatilidade anualizada": tabela.iloc[:, 0].map(volatilidade),
        "CAGR": tabela["CAGR"],
    }).dropna()
    fig = go.Figure()
    for indice, linha in dados.reset_index(drop=True).iterrows():
        cor = _cor_serie(cores, indice)
        fig.add_trace(go.Scatter(
            x=[linha["Volatilidade anualizada"]], y=[linha["CAGR"]], mode="markers+text",
            name=linha["Ação"], text=[linha["Ação"]], textposition="top center",
            marker={'size': 13, 'color': cor, 'line': {'color': cores["texto"], 'width': 1}},
            hovertemplate=(f"<b>{linha['Ação']}</b><br>Volatilidade anualizada: "
                           "%{x:.2f}%<br>CAGR: %{y:.2f}%<extra></extra>"),
        ))
    fig.update_layout(
        title={'text': "Risco e retorno", 'font': {'size': 15, 'color': cores["texto"]}, 'x': 0, 'xanchor': "left"},
        height=430, margin={'l': 8, 'r': 24, 't': 56, 'b': 16}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores["texto_2"], 'size': 12},
        showlegend=False,
    )
    fig.update_xaxes(title="Volatilidade anualizada (%)", showgrid=True, gridcolor=cores["grade"], zeroline=False)
    fig.update_yaxes(title="CAGR (%)", showgrid=True, gridcolor=cores["grade"], zeroline=True,
                     zerolinecolor=cores["negativo"], zerolinewidth=1)
    return fig


JANELA_BOLLINGER = 20


def _rgba(cor_hex: str, alfa: float) -> str:
    """Converte uma cor #rrggbb da paleta em rgba, para preenchimentos discretos."""
    r, g, b = (int(cor_hex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alfa})"


def bandas_bollinger(fechamento: pd.Series, janela: int = JANELA_BOLLINGER) -> pd.DataFrame:
    """Media movel do fechamento e bandas de 2 e 3 desvios-padrao."""
    valores = pd.to_numeric(fechamento, errors="coerce")
    media = valores.rolling(janela, min_periods=janela).mean()
    desvio = valores.rolling(janela, min_periods=janela).std(ddof=0)
    return pd.DataFrame({
        "media": media,
        "sup_2": media + 2 * desvio, "inf_2": media - 2 * desvio,
        "sup_3": media + 3 * desvio, "inf_3": media - 3 * desvio,
    }, index=valores.index)


def candlestick_bollinger(precos: pd.DataFrame, ticker: str, cores: dict,
                          janela: int = JANELA_BOLLINGER) -> go.Figure:
    """Candlestick diario com as bandas de Bollinger de 2 e 3 desvios-padrao."""
    bandas = bandas_bollinger(precos["Close"], janela)
    fig = go.Figure()

    # As bandas entram primeiro para ficarem atras dos candles; o traco pontilhado
    # e a legenda distinguem 3 de 2 desvios sem competir com as cores dos candles.
    for desvios, tracejado, largura in ((3, "dot", 1), (2, "solid", 1.2)):
        for extremo, sinal, preenchimento in (("sup", "+", None), ("inf", "-", "tonexty" if desvios == 2 else None)):
            fig.add_trace(go.Scatter(
                x=bandas.index, y=bandas[f"{extremo}_{desvios}"],
                name=f"Bollinger {desvios}σ", legendgroup=f"bollinger_{desvios}",
                showlegend=extremo == "sup", mode="lines",
                line={"color": cores["neutro"], "width": largura, "dash": tracejado},
                fill=preenchimento, fillcolor=_rgba(cores["neutro"], 0.10),
                hovertemplate=f"{sinal}{desvios}σ: US$ %{{y:,.2f}}<extra></extra>",
            ))
    fig.add_trace(go.Scatter(
        x=bandas.index, y=bandas["media"], name=f"Média móvel ({janela} pregões)", mode="lines",
        line={"color": cores["serie"][3], "width": 2},
        hovertemplate="Média: US$ %{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Candlestick(
        x=precos.index, open=precos["Open"], high=precos["High"], low=precos["Low"],
        close=precos["Close"], name=ticker, showlegend=False,
        increasing_line_color=cores["positivo"], decreasing_line_color=cores["negativo"],
        increasing_fillcolor=cores["positivo"], decreasing_fillcolor=cores["negativo"],
        line={"width": 1},
    ))

    fig.update_layout(
        title={'text': f"{ticker} — preços e bandas de Bollinger", 'font': {'size': 15, 'color': cores["texto"]},
               'x': 0, 'xanchor': "left"},
        height=500, margin={'l': 8, 'r': 48, 't': 54, 'b': 58},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores["texto_2"], 'size': 12},
        hovermode="closest",
        legend={'orientation': "h", 'yanchor': "top", 'y': -0.12, 'xanchor': "left", 'x': 0,
                'bgcolor': "rgba(0,0,0,0)", 'font': {'color': cores["texto_2"]}},
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(type="date", showgrid=False, linecolor=cores["grade"], tickcolor=cores["grade"], ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor=cores["grade"], zeroline=False,
                     title={'text': "US$ por ação", 'font': {'size': 11, 'color': cores["texto_2"]}})
    return fig


def candlestick(precos: pd.DataFrame, ticker: str, valor: float, cores: dict) -> go.Figure:
    fig = go.Figure(go.Candlestick(
        x=precos.index, open=precos["Open"], high=precos["High"], low=precos["Low"], close=precos["Close"],
        name=ticker, increasing_line_color=cores["positivo"], decreasing_line_color=cores["negativo"],
        increasing_fillcolor=cores["positivo"], decreasing_fillcolor=cores["negativo"],
    ))
    fig.add_hline(y=valor, line={'color': cores["serie"][1], 'width': 2, 'dash': "dash"},
                  annotation_text=f"Valuation DCF: US$ {valor:,.2f}", annotation_position="top left",
                  annotation_font_color=cores["serie"][1])
    fig.update_layout(
        title={'text': f"{ticker} — preço de mercado e valuation DCF", 'font': {'size': 15, 'color': cores["texto"]}, 'x': 0, 'xanchor': "left"},
        height=500, margin={'l': 8, 'r': 48, 't': 54, 'b': 16}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores["texto_2"], 'size': 12},
        hovermode="x unified", showlegend=False,
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(showgrid=False, linecolor=cores["grade"], tickcolor=cores["grade"], ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor=cores["grade"], zeroline=False,
                     title={'text': "US$ por ação", 'font': {'size': 11, 'color': cores["texto_2"]}})
    return fig


RESULTADO_LPA = {
    "Acima": "Acima da projeção",
    "Abaixo": "Abaixo da projeção",
    "Em linha": "Em linha com a projeção",
}


@st.cache_data(show_spinner=False)
def carregar_projecoes(caminho: str, ticker: str, mtime: float) -> pd.DataFrame | None:  # noqa: ARG001
    """LPA divulgado e projecao do mercado de uma empresa em ``projecoes_<setor>.xlsx``.

    Cada aba e uma empresa (nome da aba = ticker). A primeira linha traz o ticker e a
    segunda, o cabecalho ``Data | Exercício | LPA | Projeção``. O exercicio vem como
    texto ``MM/AAAA`` ou como data, conforme o arquivo. Devolve None se nao houver aba.
    """
    with pd.ExcelFile(caminho) as excel:
        aba = next((nome for nome in excel.sheet_names if nome.strip().lower() == ticker.lower()), None)
        if aba is None:
            return None
        bruto = excel.parse(aba, header=1)
    bruto.columns = [_chave_coluna(coluna) for coluna in bruto.columns]
    if not {"data", "exercicio", "lpa", "projecao"}.issubset(bruto.columns):
        return None
    exercicio = bruto["exercicio"].map(
        lambda valor: pd.Timestamp(valor) if isinstance(valor, datetime)
        else pd.to_datetime(str(valor).strip(), format="%m/%Y", errors="coerce"))
    df = pd.DataFrame({
        "divulgacao": pd.to_datetime(bruto["data"], errors="coerce"),
        "exercicio": exercicio,
        "lpa": pd.to_numeric(bruto["lpa"], errors="coerce"),
        "projecao": pd.to_numeric(bruto["projecao"], errors="coerce"),
    }).dropna(subset=["exercicio", "lpa", "projecao"]).sort_values("exercicio").reset_index(drop=True)

    limite = TOLERANCIA_LPA + 1e-9          # folga para o arredondamento de ponto flutuante
    df["periodo"] = df["exercicio"].dt.strftime("%m/%Y")
    df["surpresa"] = df["lpa"] - df["projecao"]
    # Percentual so quando a projecao nao e praticamente zero; senao ele explode.
    df["surpresa_pct"] = (df["surpresa"] / df["projecao"].abs()).where(df["projecao"].abs() >= limite) * 100
    df["resultado"] = np.select([df["surpresa"] > limite, df["surpresa"] < -limite],
                                ["Acima", "Abaixo"], default="Em linha")
    return df


def grafico_lpa_projecao(projecoes: pd.DataFrame, ticker: str, cores: dict) -> go.Figure:
    """LPA divulgado contra a projecao do mercado em cada trimestre."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=projecoes["periodo"], y=projecoes["projecao"], name="Projeção do mercado", mode="lines+markers",
        line={"color": cores["neutro"], "width": 2, "dash": "dash"},
        marker={"symbol": "circle-open", "size": 9, "color": cores["neutro"], "line": {"width": 2}},
        hovertemplate="Projeção: US$ %{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=projecoes["periodo"], y=projecoes["lpa"], name="LPA divulgado", mode="lines+markers",
        line={"color": cores["serie"][0], "width": 2}, marker={"size": 8, "color": cores["serie"][0]},
        customdata=projecoes["resultado"].map(RESULTADO_LPA),
        hovertemplate="LPA: US$ %{y:,.2f} · %{customdata}<extra></extra>",
    ))
    _layout(fig, cores, f"{ticker} — LPA divulgado e projeção do mercado — Site Investing", "US$ por ação", 2)
    fig.update_layout(height=420)
    return fig


def grafico_surpresa_lpa(projecoes: pd.DataFrame, cores: dict) -> go.Figure:
    """Diferenca entre LPA divulgado e projecao; a cor indica acima, abaixo ou em linha."""
    cor = {"Acima": cores["positivo"], "Abaixo": cores["negativo"], "Em linha": cores["neutro"]}
    percentual = [f"{valor:+.2f}%" if pd.notna(valor) else "projeção ≈ 0"
                  for valor in projecoes["surpresa_pct"]]
    surpresa = [f"US$ {float(valor):+,.2f}" if pd.notna(valor) else "—" for valor in projecoes["surpresa"]]
    fig = go.Figure(go.Bar(
        x=projecoes["periodo"], y=projecoes["surpresa"], name="Surpresa",
        marker={"color": projecoes["resultado"].map(cor).tolist(), "line": {"width": 0}},
        customdata=np.column_stack([projecoes["resultado"].map(RESULTADO_LPA), percentual,
                                    projecoes["divulgacao"].dt.strftime("%d/%m/%Y").fillna("—"), surpresa]),
        hovertemplate=("%{customdata[0]}<br>Surpresa: %{customdata[3]} (%{customdata[1]})"
                       "<br>Divulgado em %{customdata[2]}<extra></extra>"),
    ))
    return _layout(fig, cores, "Surpresa do LPA (divulgado − projeção)", "US$ por ação", 1)


# ---------------------------------------------------------------------------
# Interface Streamlit
# ---------------------------------------------------------------------------
SECOES = (
    "Fundamentalista",
    "Valuation (DCF)",
    "Comparação setorial",
    "Mercado & risco",
)


def aplicar_estilo() -> None:
    """Estilo escuro coeso para o painel, cards, abas e gráficos."""
    st.html(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #0e1117;
            color: #f0f3f6;
        }
        [data-testid="stSidebar"] {
            background-color: #161b22;
            border-right: 1px solid #30363d;
        }
        [data-testid="stMetric"] {
            background-color: #161b22;
        }
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
            font-size: 1.55rem;
        }
        [data-testid="stMetricDelta"] {
            font-variant-numeric: tabular-nums;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.35rem;
        }
        button[data-baseweb="tab"] {
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        </style>
        """
    )


def _formatar_delta(delta: float, tipo: str) -> str:
    sinal = "+" if delta > 0 else ""
    return f"{sinal}{fmt(delta, tipo)}"


def render_cabecalho(
    titulo_empresa: str,
    ticker: str,
    setor: str,
    tipo: str,
    df: pd.DataFrame,
    arquivo: Path,
) -> None:
    periodicidade = "Anual (10-K)" if tipo == "indicators_10k" else "Trimestral (10-Q)"
    st.markdown(f"## {titulo_empresa}")
    st.markdown(
        f":blue-badge[{ticker}] :gray-badge[{nome_setor(setor)}] :violet-badge[{periodicidade}]"
    )
    st.caption(
        f"{len(df)} períodos ({df['periodo'].iloc[0]} a {df['periodo'].iloc[-1]}) · "
        f"valores monetários em US$ bilhões · arquivo `{arquivo.name}`"
    )


def render_kpis(df: pd.DataFrame, disponiveis: list[str]) -> None:
    destaques = [
        c for c in ("pl", "pvp", "ev_ebitda", "roe", "roic", "margem_liquida", "dl_ebitda", "payout")
        if c in disponiveis
    ]
    if not destaques:
        return
    periodo_atual = df["periodo"].iloc[-1]
    periodo_anterior = df["periodo"].iloc[-2] if len(df) > 1 else None
    st.subheader(f"Destaques · {periodo_atual}")
    for faixa in (destaques[:4], destaques[4:]):
        if not faixa:
            continue
        for coluna_st, coluna in zip(st.columns(len(faixa)), faixa):
            metrica, valores = METRICAS[coluna], escala(df, coluna)
            atual = valores.iloc[-1]
            anterior = valores.iloc[-2] if len(valores) > 1 else None
            delta = None if anterior is None or pd.isna(atual) or pd.isna(anterior) else float(atual - anterior)
            serie_spark = valores.dropna().tolist()
            coluna_st.metric(
                label=metrica.label,
                value=fmt(atual, metrica.tipo),
                delta=None if delta is None else _formatar_delta(delta, metrica.tipo),
                delta_color=metrica.delta_color,
                delta_description=f"vs {periodo_anterior}" if delta is not None and periodo_anterior else None,
                help=metrica.ajuda or None,
                border=True,
                chart_data=serie_spark if len(serie_spark) >= 2 else None,
                chart_type="line",
            )


def render_aba_sobre(titulo_empresa: str, ticker_arquivo: str, setor: str, empresa: str) -> None:
    with st.container(border=True):
        st.subheader(f"{titulo_empresa} ({ticker_arquivo.upper()})")
        st.write(
            SOBRE_EMPRESA.get(
                ticker_arquivo.lower(),
                "Ainda não há texto para esta empresa. Inclua-o em `SOBRE_EMPRESA`, no início do app.",
            )
        )
    # Grafo de receita: <raiz>/<setor>/<empresa>/<ticker>_grafo_receita_<periodo>.html (o mais recente).
    pasta_grafo = Path(RAIZ_GRAFO_RECEITA) / setor / empresa
    grafos = sorted(
        pasta_grafo.glob(f"{ticker_arquivo.lower()}_grafo_receita_*.html"),
        key=lambda p: p.stat().st_mtime,
    )
    if grafos:
        st.subheader("Como a empresa gera receita")
        st.caption(f"Grafo interativo: passe o mouse ou clique nos nós para ver o detalhe · `{grafos[-1].name}`")
        try:
            html_grafo = grafos[-1].read_text(encoding="utf-8")
        except OSError:
            st.warning(f"Não foi possível ler o arquivo do grafo de receita (`{grafos[-1].name}`).")
        else:
            components.html(html_grafo, height=ALTURA_GRAFO_RECEITA, scrolling=True)


def render_aba_lpa_projecao(ticker_arquivo: str, setor: str, cores: dict) -> None:
    arquivo_projecoes = Path(RAIZ_PROJECOES) / f"projecoes_{setor}.xlsx"
    projecoes = (
        carregar_projecoes(str(arquivo_projecoes), ticker_arquivo, _mtime_seguro(arquivo_projecoes))
        if arquivo_projecoes.is_file() else None
    )
    if projecoes is None or projecoes.empty:
        st.info(f"Não há projeções de LPA para {ticker_arquivo.upper()} em `{arquivo_projecoes}`.")
        return

    ultimo = projecoes.iloc[-1]
    acima = int((projecoes["resultado"] == "Acima").sum())
    abaixo = int((projecoes["resultado"] == "Abaixo").sum())
    em_linha = len(projecoes) - acima - abaixo

    col_lpa, col_proj, col_batidas, col_mediana = st.columns(4)
    col_lpa.metric(
        f"LPA divulgado · {ultimo['periodo']}",
        f"US$ {ultimo['lpa']:,.2f}",
        f"{ultimo['surpresa']:+,.2f} vs projeção",
        border=True,
    )
    col_proj.metric(
        f"Projeção do mercado · {ultimo['periodo']}",
        f"US$ {ultimo['projecao']:,.2f}",
        border=True,
    )
    col_batidas.metric(
        "Trimestres acima da projeção",
        f"{acima} de {len(projecoes)}",
        delta=f"{acima / len(projecoes):.0%} de acertos",
        delta_color="off",
        help=f"{abaixo} abaixo e {em_linha} em linha.",
        border=True,
    )
    mediana = projecoes["surpresa_pct"].median()
    col_mediana.metric(
        "Surpresa mediana",
        f"{mediana:+.1f}%" if pd.notna(mediana) else "—",
        help="Mediana da surpresa percentual; menos sensível a trimestres "
             "com projeção próxima de zero do que a média.",
        border=True,
    )

    with st.container(border=True):
        exibir_grafico(grafico_lpa_projecao(projecoes, ticker_arquivo.upper(), cores), key="lpa_projecao")
    with st.container(border=True):
        exibir_grafico(grafico_surpresa_lpa(projecoes, cores), key="lpa_surpresa")
    st.caption(
        "Exercício = mês de encerramento do trimestre fiscal. Barras azuis: LPA acima da projeção; "
        "vermelhas: abaixo; cinza: em linha (diferença de até meio centavo). "
        f"Fonte: `{arquivo_projecoes.name}`, aba `{ticker_arquivo}`."
    )

    with st.expander("Tabela de divulgações e surpresas"):
        st.dataframe(
            projecoes[["divulgacao", "periodo", "lpa", "projecao", "surpresa", "surpresa_pct", "resultado"]].iloc[::-1],
            width="stretch",
            hide_index=True,
            column_config={
                "divulgacao": st.column_config.DateColumn("Divulgação", format="DD/MM/YYYY"),
                "periodo": st.column_config.TextColumn("Exercício"),
                "lpa": st.column_config.NumberColumn("LPA (US$)", format="%.3f"),
                "projecao": st.column_config.NumberColumn("Projeção (US$)", format="%.3f"),
                "surpresa": st.column_config.NumberColumn("Surpresa (US$)", format="%+.3f"),
                "surpresa_pct": st.column_config.NumberColumn("Surpresa (%)", format="%+.1f%%"),
                "resultado": st.column_config.TextColumn("Resultado"),
            },
        )


def render_aba_explorar(df: pd.DataFrame, disponiveis: list[str], cores: dict) -> None:
    if not disponiveis:
        st.info("Nenhum indicador disponível para exploração.")
        return

    unidades_disponiveis = list(dict.fromkeys(METRICAS[c].unidade for c in disponiveis))
    with st.container(border=True):
        col_unidade, col_forma, col_zero = st.columns([3, 1.5, 1.5])
        unidade_filtro = col_unidade.pills(
            "Filtrar por unidade",
            options=["Todas", *unidades_disponiveis],
            default="Todas",
            selection_mode="single",
            key="explorar_unidade",
        ) or "Todas"
        forma = col_forma.segmented_control(
            "Tipo de gráfico",
            options=["Linha", "Barra"],
            default="Linha",
            selection_mode="single",
            key="explorar_forma",
        ) or "Linha"
        ref_zero = col_zero.toggle("Destacar linha zero", value=False, key="explorar_zero")

        opcoes_filtradas = (
            disponiveis if unidade_filtro == "Todas"
            else [c for c in disponiveis if METRICAS[c].unidade == unidade_filtro]
        )
        escolhidos = st.multiselect(
            "Indicadores (combine somente indicadores da mesma unidade)",
            options=opcoes_filtradas,
            default=opcoes_filtradas[:1],
            max_selections=len(cores["serie"]),
            format_func=lambda c: f"{METRICAS[c].label} ({METRICAS[c].unidade})",
            key=f"explorar_indicadores_{unidade_filtro}",
        )

    unidades = {METRICAS[c].unidade for c in escolhidos}
    if not escolhidos:
        st.info("Escolha ao menos um indicador.")
    elif len(unidades) > 1:
        st.warning(
            f"Unidades diferentes selecionadas ({', '.join(sorted(unidades))}). "
            "Use o filtro de unidade acima para combinar indicadores compatíveis."
        )
    else:
        titulo = " · ".join(METRICAS[c].label for c in escolhidos)
        fig = (linhas if forma == "Linha" else barras)(df, escolhidos, titulo, cores)
        if ref_zero:
            fig.add_hline(y=0, line={"color": cores["negativo"], "width": 1.5, "dash": "dot"})
        with st.container(border=True):
            exibir_grafico(fig, key="explorar_grafico")


def render_aba_dados(df: pd.DataFrame, disponiveis: list[str], arquivo: Path, tipo: str) -> None:
    tabela = pd.DataFrame({"Período": df["periodo"]})
    for coluna in disponiveis:
        tabela[f"{METRICAS[coluna].label} ({METRICAS[coluna].unidade})"] = escala(df, coluna).round(2)

    col_busca, col_orient = st.columns([2, 1.5])
    busca = col_busca.text_input(
        "Filtrar indicador",
        placeholder="Ex.: Margem, ROE, Dívida, FCF...",
        key="dados_busca",
    ).strip().lower()
    orientacao = col_orient.segmented_control(
        "Orientação",
        options=["Indicadores nas linhas", "Períodos nas linhas"],
        default="Indicadores nas linhas",
        selection_mode="single",
        key="dados_orientacao",
    ) or "Indicadores nas linhas"

    if orientacao == "Indicadores nas linhas":
        exibicao = tabela.set_index("Período").T
        if busca:
            exibicao = exibicao[exibicao.index.str.lower().str.contains(busca, regex=False)]
        st.dataframe(exibicao, width="stretch")
        csv_exibido = exibicao.to_csv().encode("utf-8")
    else:
        colunas_visiveis = ["Período"] + [
            c for c in tabela.columns[1:] if not busca or busca in c.lower()
        ]
        exibicao = tabela[colunas_visiveis]
        st.dataframe(exibicao, width="stretch", hide_index=True)
        csv_exibido = exibicao.to_csv(index=False).encode("utf-8")

    col_dl1, col_dl2, _ = st.columns([1.4, 1.4, 3])
    col_dl1.download_button(
        "Baixar tabela exibida (CSV)",
        csv_exibido,
        file_name=f"{arquivo.stem}_{tipo}_formatado.csv",
        mime="text/csv",
        width="stretch",
    )
    col_dl2.download_button(
        "Baixar dados brutos filtrados (CSV)",
        df.drop(columns=["_data"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name=f"{arquivo.stem}_{tipo}.csv",
        mime="text/csv",
        width="stretch",
    )


def render_fundamentalista(
    df: pd.DataFrame,
    disponiveis: list[str],
    titulo_empresa: str,
    ticker_arquivo: str,
    setor: str,
    empresa: str,
    tipo: str,
    arquivo: Path,
    aviso_lpa: str | None,
    cores: dict,
) -> None:
    def existentes(*colunas: str) -> list[str]:
        return [coluna for coluna in colunas if coluna in disponiveis]

    render_cabecalho(titulo_empresa, ticker_arquivo.upper(), setor, tipo, df, arquivo)
    render_kpis(df, disponiveis)
    st.divider()

    (
        aba_sobre,
        aba_multiplos,
        aba_rentabilidade,
        aba_endividamento,
        aba_caixa,
        aba_proventos,
        aba_qualidade,
        aba_lpa_proj,
        aba_explorar,
        aba_dados,
    ) = st.tabs(
        [
            "Sobre",
            "Múltiplos",
            "Rentabilidade",
            "Endividamento",
            "Fluxo de caixa",
            "Proventos",
            "Qualidade & fraude",
            "LPA vs projeção",
            "Explorar",
            "Dados",
        ],
        key="tabs_fundamentalista",
        on_change="rerun",
    )

    with aba_sobre:
        if aba_sobre.open:
            render_aba_sobre(titulo_empresa, ticker_arquivo, setor, empresa)

    with aba_multiplos:
        if aba_multiplos.open:
            bloco(
                df,
                cores,
                [
                    (linhas, existentes("pl_damodaran", "pl", "pvp", "ev_ebitda"), "Múltiplos de mercado"),
                    (linhas, existentes("lp"), "Earnings yield (L/P)"),
                    (barras, existentes("valor_mercado"), "Valor de mercado"),
                    (barras, existentes("lpa"), "LPA (ajustado por desdobramentos)"),
                ],
                prefixo_chave="mult_",
            )
            if aviso_lpa:
                st.caption(aviso_lpa)

    with aba_rentabilidade:
        if aba_rentabilidade.open:
            bloco(
                df,
                cores,
                [
                    (linhas, existentes("roe", "roic"), "ROE e ROIC"),
                    (linhas, existentes("margem_liquida", "margem_bruta", "margem_operacional", "margem_ebitda"), "Margens"),
                    (barras, existentes("ebitda"), "EBITDA"),
                    (linhas, existentes("reinvestment_rate"), "Taxa de reinvestimento"),
                ],
                prefixo_chave="rent_",
            )

    with aba_endividamento:
        if aba_endividamento.open:
            bloco(
                df,
                cores,
                [
                    (barras, existentes("divida_bruta", "caixa", "divida_liquida"), "Dívida bruta, caixa e dívida líquida"),
                    (linhas, existentes("dl_ebitda", "dl_pl"), "Alavancagem"),
                ],
                prefixo_chave="endiv_",
            )

    with aba_caixa:
        if aba_caixa.open:
            bloco(
                df,
                cores,
                [
                    (barras, existentes("fco", "fci", "fcf"), "Fluxos de caixa (FCO, FCI, FCF)"),
                    (barras, existentes("free_cash_flow", "adjusted_free_cash_flow", "sbc"), "Free cash flow e SBC"),
                    (linhas_com_referencia_zero, existentes("free_cash_flow_yield"), "Free cash flow yield"),
                    (barras, existentes("capex", "net_capex", "rd", "adj_net_capex"), "Capex e P&D"),
                    (barras, existentes("fcfe", "fcff"), "FCFE e FCFF"),
                    (barras, existentes("working_capital"), "Capital de giro"),
                    (linhas, existentes("dso", "dio", "dpo"), "Prazos operacionais (DSO, DIO, DPO)"),
                ],
                prefixo_chave="caixa_",
            )

    with aba_proventos:
        if aba_proventos.open:
            bloco(
                df,
                cores,
                [
                    (barras, existentes("buyback"), "Recompra de ações"),
                    (linhas, existentes("dpa"), "Dividendos por ação"),
                    (linhas, existentes("payout"), "Payout"),
                ],
                prefixo_chave="prov_",
            )

    with aba_qualidade:
        if aba_qualidade.open:
            bloco(
                df,
                cores,
                [
                    (linhas, existentes("cfo_ll", "fcf_ll"), "Qualidade dos lucros"),
                    (linhas, existentes("cfo_ebitda", "capex_depreciacao"), "Conversão de caixa e reinvestimento"),
                    (linhas, existentes("accrual_ratio", "recebiveis_receita"), "Accruals e recebíveis"),
                ],
                prefixo_chave="qual_",
            )
            if "dso" in disponiveis:
                arquivo_demonstrativo = arquivo_demonstrativo_de(arquivo, tipo)
                if arquivo_demonstrativo.is_file():
                    receita = carregar_receita(
                        str(arquivo_demonstrativo), tipo, _mtime_seguro(arquivo_demonstrativo)
                    )
                    grafico_receita_dso = receita_dso(df, receita, cores)
                    if grafico_receita_dso is not None:
                        with st.container(border=True):
                            exibir_grafico(grafico_receita_dso, key="qual_receita_dso")
                    else:
                        st.info("Não há períodos em comum entre Receita e DSO.")
                else:
                    st.info("O demonstrativo de resultados necessário para comparar Receita e DSO não foi encontrado.")

    with aba_lpa_proj:
        if aba_lpa_proj.open:
            render_aba_lpa_projecao(ticker_arquivo, setor, cores)

    with aba_explorar:
        if aba_explorar.open:
            render_aba_explorar(df, disponiveis, cores)

    with aba_dados:
        if aba_dados.open:
            render_aba_dados(df, disponiveis, arquivo, tipo)


def render_dcf(
    catalogo: dict,
    titulo_empresa: str,
    ticker_arquivo: str,
    setor: str,
    empresa: str,
    cores: dict,
) -> None:
    ticker_upper = ticker_arquivo.upper()
    st.markdown("## Valuation (DCF)")
    st.caption(f"Empresa selecionada: **{titulo_empresa} ({ticker_upper})** · {nome_setor(setor)}")

    aba_empresa, aba_painel = st.tabs(
        ["Empresa selecionada", "Painel geral (DCF)"],
        key="tabs_dcf",
        on_change="rerun",
    )

    with aba_empresa:
        if aba_empresa.open:
            arquivo_valuation = arquivo_valuation_mais_recente(setor, empresa)
            if arquivo_valuation is None:
                st.info("Não há arquivo de valuation para esta empresa no diretório de valuations.")
            else:
                with st.spinner("Lendo o valuation mais recente..."):
                    resultado_val = carregar_valuation(str(arquivo_valuation), _mtime_seguro(arquivo_valuation))
                if resultado_val is None:
                    st.warning(f"Não foi possível obter o valuation por ação de `{arquivo_valuation.name}`.")
                else:
                    opcoes_candlestick = {"6 meses": "6mo", "1 ano": "1y", "2 anos": "2y"}
                    intervalo_candlestick = st.segmented_control(
                        "Histórico de preços",
                        options=list(opcoes_candlestick),
                        default="1 ano",
                        selection_mode="single",
                        key="dcf_intervalo_candlestick",
                    ) or "1 ano"
                    with st.spinner(f"Baixando preços de {ticker_upper}..."):
                        precos = carregar_ohlc(ticker_upper, opcoes_candlestick[intervalo_candlestick])
                    if precos.empty:
                        st.warning(f"Não foi possível obter as cotações OHLC de {ticker_upper}.")
                    else:
                        preco_fechamento = float(precos["Close"].iloc[-1])
                        upside_downside, situacao = classificar_valuation(preco_fechamento, resultado_val.valor)
                        col_preco, col_val, col_upside, col_sit = st.columns(4)
                        col_preco.metric("Preço de fechamento", f"US$ {preco_fechamento:,.2f}", border=True)
                        col_val.metric("Valuation DCF", f"US$ {resultado_val.valor:,.2f}", border=True)
                        col_upside.metric(
                            "Upside / Downside",
                            f"{upside_downside:+.2f}%" if pd.notna(upside_downside) else "—",
                            delta=f"US$ {resultado_val.valor - preco_fechamento:+,.2f} por ação",
                            delta_color="normal",
                            border=True,
                        )
                        col_sit.metric("Situação", situacao, border=True)

                        with st.container(border=True):
                            exibir_grafico(
                                candlestick(precos, ticker_upper, resultado_val.valor, cores),
                                key="dcf_candlestick",
                            )
                        st.caption(
                            f"Valuation obtido de `{arquivo_valuation.name}`, na aba `{resultado_val.aba_origem}`. "
                            "Upside/Downside = (Valuation ÷ Preço de fechamento − 1)."
                        )

    with aba_painel:
        if aba_painel.open:
            with st.spinner("Lendo valuations e preços de fechamento..."):
                tabela_valuation = tabela_dcf_valuation(catalogo)
            if tabela_valuation.empty:
                st.info("Nenhuma empresa encontrada no catálogo.")
                return

            com_dcf = tabela_valuation.dropna(subset=["Valuation"])
            subvalorizadas = int((tabela_valuation["Status"] == "Subvalorizada").sum())
            sobrevalorizadas = int((tabela_valuation["Status"] == "Sobrevalorizada").sum())
            melhor_upside = com_dcf.sort_values("Upside/Downside", ascending=False).iloc[0] if not com_dcf.empty and com_dcf["Upside/Downside"].notna().any() else None

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Empresas com DCF", f"{len(com_dcf)} de {len(tabela_valuation)}", border=True)
            c2.metric("Subvalorizadas", str(subvalorizadas), border=True)
            c3.metric("Sobrevalorizadas", str(sobrevalorizadas), border=True)
            if melhor_upside is not None:
                c4.metric(
                    "Maior upside",
                    f"{melhor_upside['Ticker']} ({melhor_upside['Upside/Downside']:+.1f}%)",
                    delta=f"DCF US$ {melhor_upside['Valuation']:,.2f}",
                    delta_color="off",
                    border=True,
                )
            else:
                c4.metric("Maior upside", "—", border=True)

            with st.container(border=True):
                col_f_setor, col_f_status = st.columns([2, 2])
                setores_opcoes = sorted(tabela_valuation["Setor"].unique())
                setores_dcf = col_f_setor.multiselect(
                    "Setores",
                    options=setores_opcoes,
                    default=setores_opcoes,
                    key="dcf_filtro_setores",
                )
                status_filtro = col_f_status.pills(
                    "Situação",
                    options=["Todas", "Subvalorizada", "Sobrevalorizada", "Sem DCF"],
                    default="Todas",
                    selection_mode="single",
                    key="dcf_filtro_status",
                ) or "Todas"

            filtrada = tabela_valuation[tabela_valuation["Setor"].isin(setores_dcf)].copy()
            if status_filtro == "Sem DCF":
                filtrada = filtrada[filtrada["Status"] == "—"]
            elif status_filtro != "Todas":
                filtrada = filtrada[filtrada["Status"] == status_filtro]
            filtrada = filtrada.sort_values("Upside/Downside", ascending=False, na_position="last")

            fig_upside = grafico_upside_dcf(filtrada, cores, ticker_upper)
            if fig_upside is not None:
                with st.container(border=True):
                    exibir_grafico(fig_upside, key="dcf_barras_upside")

            st.dataframe(
                filtrada.style.map(lambda v: cor_variacao_valuation(v, cores), subset=["Upside/Downside"]),
                width="stretch",
                hide_index=True,
                column_config={
                    "Empresa": st.column_config.TextColumn("Empresa"),
                    "Setor": st.column_config.TextColumn("Setor"),
                    "Ticker": st.column_config.TextColumn("Ticker"),
                    "Preço de fechamento": st.column_config.NumberColumn("Preço de fechamento", format="US$ %.2f"),
                    "Valuation": st.column_config.NumberColumn("Valuation DCF", format="US$ %.2f"),
                    "Upside/Downside": st.column_config.NumberColumn("Upside/Downside", format="%+.2f%%"),
                    "Status": st.column_config.TextColumn("Status"),
                    "Fonte": st.column_config.TextColumn("Fonte"),
                },
            )
            st.download_button(
                "Baixar tabela DCF (CSV)",
                filtrada.to_csv(index=False).encode("utf-8"),
                file_name="dcf_valuation_eua.csv",
                mime="text/csv",
            )


def render_comparacao_setorial(
    catalogo: dict,
    tipo: str,
    titulo_empresa: str,
    cores: dict,
) -> None:
    periodicidade = "Anual (10-K)" if tipo == "indicators_10k" else "Trimestral (10-Q)"
    st.markdown("## Comparação setorial de múltiplos")
    st.caption(
        f"Periodicidade: **{periodicidade}** (`{tipo}`). "
        f"**{titulo_empresa}** aparece destacada em azul nos gráficos."
    )

    with st.container(border=True):
        col_setores, col_periodo = st.columns([3, 2])
        setores_sel = col_setores.multiselect(
            "Setores",
            sorted(catalogo),
            default=sorted(catalogo),
            format_func=nome_setor,
            key="comp_setores",
        )
        modo = col_periodo.segmented_control(
            "Período de comparação",
            options=["Último de cada empresa", "Período específico"],
            default="Último de cada empresa",
            selection_mode="single",
            key="comp_modo",
        ) or "Último de cada empresa"
        periodo_ranking = None
        if modo == "Período específico":
            opcoes = periodos_do_catalogo(catalogo, tipo, setores_sel)
            if opcoes:
                periodo_ranking = col_periodo.selectbox("Período", opcoes, key="comp_periodo_especifico")

        categoria = st.pills(
            "Categoria de indicadores",
            options=list(CATEGORIAS_RANKING),
            default="Todos",
            selection_mode="single",
            key="comp_categoria",
        ) or "Todos"

    dados = comparativo(catalogo, tipo, setores_sel, periodo_ranking)
    if dados.empty:
        st.info("Selecione ao menos um setor com empresas no período escolhido.")
        return

    if periodo_ranking is None and dados["Período"].nunique() > 1:
        st.warning(
            "As empresas têm últimos períodos diferentes. Para comparar a mesma data, "
            "escolha **Período específico** acima."
        )

    colunas_ranking = CATEGORIAS_RANKING[categoria]
    for inicio in range(0, len(colunas_ranking), 2):
        par = colunas_ranking[inicio:inicio + 2]
        colunas_st = st.columns(2) if len(par) == 2 else [st.container()]
        for coluna_st, coluna in zip(colunas_st, par):
            with coluna_st:
                with st.container(border=True):
                    exibir_grafico(ranking_barras(dados, coluna, cores, titulo_empresa), key=f"rank_{coluna}")

    st.subheader("Tabela comparativa")
    st.dataframe(
        dados.round(2),
        width="stretch",
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(f"{METRICAS[c].label} ({METRICAS[c].unidade})", format="%.2f")
            for c in RANKING
        },
    )
    st.download_button(
        "Baixar tabela comparativa (CSV)",
        dados.round(2).to_csv(index=False).encode("utf-8"),
        file_name=f"comparativo_{tipo}.csv",
        mime="text/csv",
    )


def _alternar_tickers_mercado(tickers_grupo: list[str]) -> None:
    """Adiciona os tickers do grupo à seleção de Mercado & risco (ou remove se todos já estiverem)."""
    atuais = list(dict.fromkeys(
        str(t).strip().upper() for t in st.session_state.get("indicadores_gerais_acoes", []) if str(t).strip()
    ))
    conjunto_atual = set(atuais)
    if set(tickers_grupo).issubset(conjunto_atual):
        remover = set(tickers_grupo)
        st.session_state["indicadores_gerais_acoes"] = [t for t in atuais if t not in remover]
    else:
        st.session_state["indicadores_gerais_acoes"] = list(dict.fromkeys([*atuais, *tickers_grupo]))


def _definir_tickers_mercado(tickers_novos: list[str]) -> None:
    st.session_state["indicadores_gerais_acoes"] = list(dict.fromkeys(tickers_novos))


def render_mercado_risco(catalogo: dict, ticker_atual: str, cores: dict) -> None:
    st.markdown("## Mercado & risco")
    st.caption("Análise de preços, bandas de Bollinger, retornos, volatilidade, risco e correlação via Yahoo Finance.")

    acoes = {
        ticker_do_arquivo(caminho_empresa).upper(): nome_empresa(nome_empresa_pasta)
        for empresas in catalogo.values()
        for nome_empresa_pasta, caminho_empresa in empresas.items()
    }
    tickers_por_setor = {
        setor: sorted(ticker_do_arquivo(caminho_empresa).upper() for caminho_empresa in empresas.values())
        for setor, empresas in sorted(catalogo.items())
    }
    periodos_mercado = {"2 anos": "2y", "5 anos": "5y", "10 anos": "10y"}

    if "indicadores_gerais_acoes" not in st.session_state:
        st.session_state["indicadores_gerais_acoes"] = [ticker_atual]
    selecionados_estado = [
        str(t).strip().upper() for t in st.session_state["indicadores_gerais_acoes"] if str(t).strip()
    ]
    opcoes_acoes = sorted(set(acoes) | set(selecionados_estado))

    with st.container(border=True):
        col_acoes, col_hist = st.columns([3, 1.5])
        tickers = col_acoes.multiselect(
            "Ações (selecione abaixo, clique em um setor ou digite tickers externos)",
            options=opcoes_acoes,
            format_func=lambda ticker: (
                f"{ticker} — {acoes[ticker]}" if ticker in acoes else f"{str(ticker).upper()} (ticker manual)"
            ),
            accept_new_options=True,
            placeholder="Selecione ou digite um ticker (ex.: MSFT)",
            key="indicadores_gerais_acoes",
        )
        periodo_mercado = col_hist.segmented_control(
            "Histórico de preços",
            options=list(periodos_mercado),
            default="2 anos",
            selection_mode="single",
            key="indicadores_gerais_periodo",
        ) or "2 anos"

        st.caption("Adicionar empresas por setor:")
        conjunto_selecionado = {str(t).strip().upper() for t in tickers if str(t).strip()}
        with st.container(horizontal=True, gap="small"):
            for setor_chave, tickers_setor in tickers_por_setor.items():
                todos_no_setor = bool(tickers_setor) and set(tickers_setor).issubset(conjunto_selecionado)
                prefixo = "✓" if todos_no_setor else "+"
                st.button(
                    f"{prefixo} {nome_setor(setor_chave)} ({len(tickers_setor)})",
                    key=f"mercado_setor_{setor_chave}",
                    type="primary" if todos_no_setor else "secondary",
                    on_click=_alternar_tickers_mercado,
                    args=(tickers_setor,),
                    help=(
                        "Clique para remover os tickers deste setor"
                        if todos_no_setor
                        else f"Adicionar todos os {len(tickers_setor)} tickers de {nome_setor(setor_chave)}"
                    ),
                )
            todos_tickers = sorted(acoes)
            todos_selecionados = bool(todos_tickers) and set(todos_tickers).issubset(conjunto_selecionado)
            st.button(
                f"Todos ({len(todos_tickers)})",
                key="mercado_setor_todos",
                type="primary" if todos_selecionados else "secondary",
                on_click=_definir_tickers_mercado,
                args=(todos_tickers,),
                help="Selecionar todas as empresas do catálogo",
            )
            st.button(
                "Limpar",
                key="mercado_setor_limpar",
                on_click=_definir_tickers_mercado,
                args=([],),
                disabled=not conjunto_selecionado,
                help="Limpar a seleção atual",
            )

    tickers = list(dict.fromkeys(str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()))
    if not tickers:
        st.info("Escolha ao menos uma ação.")
        return

    periodo_yf = periodos_mercado[periodo_mercado]
    with st.spinner("Baixando preços das ações selecionadas..."):
        precos_acoes = carregar_precos_fechamento(tuple(tickers), periodo_yf)
    if precos_acoes.empty:
        st.warning("Não foi possível obter os preços das ações selecionadas.")
        return

    aba_bollinger, aba_retornos, aba_volatilidade, aba_risco = st.tabs(
        [
            "Preços & Bollinger",
            "Retorno & momentum",
            "Volatilidade & distribuição",
            "Risco, retorno & correlação",
        ],
        key="tabs_mercado",
        on_change="rerun",
    )

    with aba_bollinger:
        if aba_bollinger.open:
            st.caption(
                f"Candlesticks diários com bandas de Bollinger de 2 e 3 desvios-padrão "
                f"sobre a média móvel de {JANELA_BOLLINGER} pregões."
            )
            for ticker_acao in tickers:
                with st.spinner(f"Baixando cotações OHLC de {ticker_acao}..."):
                    ohlc = carregar_ohlc(ticker_acao, periodo_yf)
                if ohlc.empty:
                    st.warning(f"Não foi possível obter as cotações OHLC de {ticker_acao}.")
                else:
                    with st.container(border=True):
                        exibir_grafico(
                            candlestick_bollinger(ohlc, ticker_acao, cores),
                            key=f"candlestick_bollinger_{ticker_acao}",
                        )

    with aba_retornos:
        if aba_retornos.open:
            retorno_acumulado = precos_acoes.apply(
                lambda serie: serie / serie.dropna().iloc[0] - 1 if serie.notna().any() else serie
            ).dropna(how="all")
            grafico_retorno = linhas_mercado(retorno_acumulado, "Retorno acumulado", "%", cores, formato="pct")
            grafico_retorno.add_hline(y=0, line={'color': cores["negativo"], 'width': 1.5, 'dash': "dot"})
            with st.container(border=True):
                exibir_grafico(grafico_retorno, key="mercado_retorno_acumulado")

            heatmap = heatmap_retornos_anuais(precos_acoes, cores)
            if heatmap is None:
                st.info("O histórico selecionado não contém anos suficientes para calcular os retornos anuais.")
            else:
                with st.container(border=True):
                    exibir_grafico(heatmap, key="mercado_heatmap_anual")

            momentum = (precos_acoes - precos_acoes.shift(252)).dropna(how="all")
            if momentum.empty:
                st.info("O histórico selecionado não contém 252 pregões para calcular o momentum de um ano.")
            else:
                grafico_momentum = linhas_mercado(momentum, "Momentum — 1 ano (252 pregões)", "US$", cores)
                grafico_momentum.add_hline(y=0, line={'color': cores["negativo"], 'width': 1.5, 'dash': "dot"})
                with st.container(border=True):
                    exibir_grafico(grafico_momentum, key="mercado_momentum")

    with aba_volatilidade:
        if aba_volatilidade.open:
            retornos_log = np.log(precos_acoes / precos_acoes.shift(1))
            volatilidade = (retornos_log.rolling(252, min_periods=252).std() * (252 ** 0.5)).dropna(how="all")
            volatilidade_movel = (retornos_log.rolling(60, min_periods=60).std() * (252 ** 0.5)).dropna(how="all")

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                if volatilidade.empty:
                    st.info("O histórico selecionado não contém 252 pregões para calcular a volatilidade anualizada.")
                else:
                    with st.container(border=True):
                        exibir_grafico(
                            linhas_mercado(volatilidade, "Volatilidade anualizada (252 pregões)", "%", cores, formato="pct"),
                            key="mercado_vol_252",
                        )
            with col_v2:
                if volatilidade_movel.empty:
                    st.info("O histórico selecionado não contém 60 pregões para calcular a volatilidade móvel.")
                else:
                    with st.container(border=True):
                        exibir_grafico(
                            linhas_mercado(volatilidade_movel, "Volatilidade móvel (60 pregões)", "%", cores, formato="pct"),
                            key="mercado_vol_60",
                        )

            fig_hist = grafico_retornos_logaritmicos(precos_acoes, cores)
            if fig_hist is None:
                st.info("Não há pregões suficientes para gerar os histogramas de retornos logarítmicos.")
            else:
                with st.container(border=True):
                    exibir_grafico(fig_hist, key="mercado_retornos_log")

    with aba_risco:
        if aba_risco.open:
            st.caption("Beta contra o S&P 500; CAGR do período selecionado; VaR e CVaR diários a 95% de confiança.")
            with st.spinner("Calculando os indicadores de risco e retorno..."):
                precos_mercado = carregar_precos_fechamento(("^GSPC",), periodo_yf)
            if precos_mercado.empty or precos_mercado["^GSPC"].dropna().empty:
                st.warning("Não foi possível obter os preços do S&P 500 para calcular o beta.")
            else:
                tabela_risco = tabela_risco_retorno(precos_acoes, precos_mercado["^GSPC"])
                st.dataframe(
                    tabela_risco,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Beta": st.column_config.NumberColumn("Beta", format="%.2f"),
                        "Hurst": st.column_config.NumberColumn("Hurst", format="%.3f"),
                        "CAGR": st.column_config.NumberColumn("CAGR", format="%.2f%%"),
                        "Maior drawdown": st.column_config.NumberColumn("Maior drawdown", format="%.2f%%"),
                        "VaR": st.column_config.NumberColumn("VaR", format="%.2f%%"),
                        "CVaR": st.column_config.NumberColumn("CVaR", format="%.2f%%"),
                        "VaR (student-t)": st.column_config.NumberColumn("VaR (student-t)", format="%.2f%%"),
                        "CVaR (student-t)": st.column_config.NumberColumn("CVaR (student-t)", format="%.2f%%"),
                    },
                )
                st.caption(
                    "Hurst: abaixo de 0,5 indica reversão à média; perto de 0,5, comportamento aleatório; "
                    "acima de 0,5, persistência de tendência."
                )
                col_r1, col_r2 = st.columns(2)
                with col_r1:
                    with st.container(border=True):
                        exibir_grafico(grafico_risco_retorno(precos_acoes, tabela_risco, cores), key="mercado_risco_retorno")
                with col_r2:
                    heatmap_correlacoes = heatmap_correlacao(precos_acoes, cores)
                    if heatmap_correlacoes is not None:
                        with st.container(border=True):
                            exibir_grafico(heatmap_correlacoes, key="mercado_correlacao")


def main() -> None:
    st.set_page_config(page_title="Indicadores fundamentalistas — EUA", page_icon="📊", layout="wide")
    aplicar_estilo()
    cores = PALETA["dark"]

    st.sidebar.markdown("### 📊 Indicadores EUA")
    secao = st.sidebar.radio("Navegação", SECOES, key="secao_ativa")
    st.sidebar.divider()

    with st.sidebar.expander("Configurações e dados", expanded=False):
        raiz = st.text_input("Diretório dos indicadores", value=RAIZ_PADRAO)
        if st.button("Recarregar dados e preços", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    if not Path(raiz).is_dir():
        st.error(f"Diretório não encontrado: `{raiz}`")
        st.stop()
    catalogo = mapear(raiz)
    if not catalogo:
        st.error(f"Nenhum arquivo no padrão `<setor>/<empresa>/<ticker>_indicators.xlsx` em `{raiz}`.")
        st.stop()

    st.sidebar.subheader("Empresa")
    setor = st.sidebar.selectbox(
        "Setor",
        sorted(catalogo),
        format_func=lambda s: f"{nome_setor(s)} ({len(catalogo[s])})",
    )
    empresa = st.sidebar.selectbox(
        "Empresa",
        sorted(catalogo[setor]),
        format_func=lambda e: f"{nome_empresa(e)} ({ticker_do_arquivo(catalogo[setor][e]).upper()})",
    )
    caminho = catalogo[setor][empresa]
    tipo = st.sidebar.segmented_control(
        "Periodicidade",
        options=["indicators_10k", "indicators_10q"],
        default="indicators_10k",
        selection_mode="single",
        format_func=lambda valor: "Anual (10-K)" if valor == "indicators_10k" else "Trimestral (10-Q)",
    ) or "indicators_10k"

    arquivo = Path(caminho)
    ticker_arquivo = ticker_do_arquivo(arquivo)
    titulo_empresa = nome_empresa(empresa)
    arquivo_resultados = arquivo_demonstrativo_de(arquivo, tipo)

    try:
        df = carregar(caminho, tipo, _mtime_seguro(arquivo), _mtime_seguro(arquivo_resultados))
    except ValueError:
        st.error(f"A aba `{tipo}` não foi encontrada em `{arquivo.name}`.")
        st.stop()

    if df.empty:
        st.warning(f"A aba `{tipo}` em `{arquivo.name}` não contém períodos válidos.")
        st.stop()

    aviso_lpa = None
    if secao == "Fundamentalista" and arquivo_resultados.is_file():
        lpa_publicado = carregar_lpa(str(arquivo_resultados), tipo, _mtime_seguro(arquivo_resultados))
        if not lpa_publicado.empty:
            desdobramentos = carregar_desdobramentos(ticker_arquivo.upper())
            if desdobramentos is None:
                aviso_lpa = (
                    "Não foi possível obter o histórico de desdobramentos no Yahoo Finance; "
                    "o LPA aparece como publicado, sem ajuste."
                )
                desdobramentos = pd.Series(dtype=float)
            lpa_publicado = lpa_publicado.assign(lpa=ajustar_desdobramentos(lpa_publicado, desdobramentos, tipo))
            df = df.merge(lpa_publicado[["periodo", "lpa"]], on="periodo", how="left")
    disponiveis = [coluna for coluna in METRICAS if coluna in df.columns]

    periodos = df["periodo"].tolist()
    if secao == "Fundamentalista":
        st.sidebar.subheader("Período")
        if len(periodos) >= 2:
            inicio, fim = st.sidebar.select_slider(
                "Intervalo",
                options=periodos,
                value=(periodos[0], periodos[-1]),
                label_visibility="collapsed",
            )
            idx_inicio, idx_fim = periodos.index(inicio), periodos.index(fim)
            df = df.iloc[idx_inicio:idx_fim + 1].reset_index(drop=True)
        else:
            st.sidebar.caption(f"Período único disponível: **{periodos[0]}**")

    if secao == "Fundamentalista":
        render_fundamentalista(
            df=df,
            disponiveis=disponiveis,
            titulo_empresa=titulo_empresa,
            ticker_arquivo=ticker_arquivo,
            setor=setor,
            empresa=empresa,
            tipo=tipo,
            arquivo=arquivo,
            aviso_lpa=aviso_lpa,
            cores=cores,
        )
    elif secao == "Valuation (DCF)":
        render_dcf(
            catalogo=catalogo,
            titulo_empresa=titulo_empresa,
            ticker_arquivo=ticker_arquivo,
            setor=setor,
            empresa=empresa,
            cores=cores,
        )
    elif secao == "Comparação setorial":
        render_comparacao_setorial(
            catalogo=catalogo,
            tipo=tipo,
            titulo_empresa=titulo_empresa,
            cores=cores,
        )
    else:
        render_mercado_risco(
            catalogo=catalogo,
            ticker_atual=ticker_arquivo.upper(),
            cores=cores,
        )


if __name__ == "__main__":
    main()
