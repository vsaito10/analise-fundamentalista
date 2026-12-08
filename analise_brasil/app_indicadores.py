"""
Dashboard Streamlit dos indicadores fundamentalistas.

Uso:
    streamlit run analise_brasil/app_indicadores.py

Lê os arquivos gerados em `historico-arquivos/indicadores_fundamentalistas`,
organizados como `<setor>/<ticker>/<ticker>_indicadores_<anual|trimestral>.csv`
(CSV separado por `;`, uma linha por período em `dt_refer`).

Observação sobre unidades: os valores monetários das demonstrações vêm da CVM
em R$ mil; o valor de mercado vem em R$ (unidade). O app converte tudo para
R$ bilhões nos gráficos.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from curl_cffi.requests import RequestsError
from plotly.subplots import make_subplots
from scipy.stats import norm
from scipy.stats import t as student_t
from yfinance.exceptions import YFException

RAIZ_PADRAO = r'C:\B3\historico-arquivos\indicadores_fundamentalistas'

# Rótulos dos setores (o nome da pasta é sem acento); o fallback cobre setores novos
SETORES = {
    'aluguel': 'Aluguel',
    'bebida': 'Bebida',
    'celulose': 'Celulose',
    'energia-eletrica': 'Energia elétrica',
    'farmacia': 'Farmácia',
    'maq-equip': 'Máquinas e equipamentos',
    'material-aeronautico': 'Material aeronáutico',
    'mineracao': 'Mineração',
    'petroleo': 'Petróleo',
    'varejo': 'Varejo',
}

# Os diretórios dos indicadores usam o código-base da empresa. Esta tabela
# preserva o ticker completo que foi utilizado para calcular os indicadores e
# que o Yahoo Finance reconhece para consultar os preços da B3.
TICKERS_B3 = {
    'abev': 'ABEV3.SA', 'alup': 'ALUP3.SA', 'axia': 'AXIA3.SA', 'azza': 'AZZA3.SA',
    'ceab': 'CEAB3.SA', 'cmig': 'CMIG3.SA', 'cple': 'CPLE3.SA', 'egie': 'EGIE3.SA',
    'embj': 'EMBJ3.SA', 'enev': 'ENEV3.SA', 'eqtl': 'EQTL3.SA', 'isae': 'ISAE3.SA',
    'klbn': 'KLBN3.SA', 'lren': 'LREN3.SA', 'mils': 'MILS3.SA', 'petr': 'PETR3.SA',
    'prio': 'PRIO3.SA', 'radl': 'RADL3.SA', 'rani': 'RANI3.SA', 'rent': 'RENT3.SA',
    'sbfg': 'SBFG3.SA', 'suzb': 'SUZB3.SA', 'taee': 'TAEE3.SA', 'vale': 'VALE3.SA',
    'viva': 'VIVA3.SA', 'vulc': 'VULC3.SA', 'wege': 'WEGE3.SA',
}

# Grafo de receita da aba "Sobre a empresa": <raiz>/<setor>/<ticker>/<ticker>_grafo_receita_<periodo>.html
RAIZ_GRAFO_RECEITA = r'C:\B3\historico-arquivos\grafo_receita'
ALTURA_GRAFO_RECEITA = 1450

# Texto curto da aba "Sobre a empresa", por código-base (nome da pasta da empresa).
SOBRE_EMPRESA = {
    'abev': 'A Ambev é a maior cervejaria da América Latina e é controlada pela belga AB InBev. Produz e vende cervejas '
            'de marcas como Brahma, Skol, Antarctica, Stella Artois, Budweiser, Corona e Michelob Ultra, além de '
            'refrigerantes (Guaraná Antarctica e engarrafamento da Pepsi), águas e bebidas não alcoólicas. Opera no '
            'Brasil, na América Central e Caribe, na América do Sul e no Canadá, e vende principalmente para bares e '
            'mercados, em boa parte pela plataforma digital BEES; também tem o app de entregas Zé Delivery.',
    'alup': 'A Alupar é uma holding brasileira de energia focada principalmente em transmissão de energia elétrica, com '
            'linhas no Brasil, na Colômbia e no Peru. Também tem usinas de geração (hidrelétricas, PCHs, eólicas e '
            'solares). A maior parte da receita vem da Receita Anual Permitida (RAP) das concessões de transmissão, '
            'definida em leilão e corrigida pela inflação, o que dá previsibilidade ao caixa.',
    'axia': 'A Axia Energia, nome adotado em 2025 pela antiga Eletrobras, é a maior empresa de energia elétrica da América '
            'Latina. Tem um grande parque de geração, majoritariamente hidrelétrico e de baixa emissão, e uma das maiores '
            'redes de transmissão do país. Privatizada em 2022, vende energia em contratos de longo prazo nos mercados '
            'regulado e livre e recebe a Receita Anual Permitida (RAP) das linhas de transmissão.',
    'azza': 'A Azzas 2154 nasceu em 2024 da fusão da Arezzo&Co com o Grupo Soma e é a maior empresa de moda e calçados '
            'do Brasil. Reúne marcas como Arezzo, Schutz, Anacapri, Alexandre Birman, Farm, Animale, Hering, Foxton e '
            'Maria Filó, vendidas em lojas próprias, franquias, lojas multimarcas e e-commerce. A Farm também cresce no '
            'exterior com a Farm Rio.',
    'ceab': 'A C&A Modas é uma das maiores varejistas de moda do Brasil, com centenas de lojas e e-commerce. Vende roupas '
            'femininas, masculinas e infantis, calçados, acessórios, beleza e celulares. Além da venda de mercadorias, '
            'tem receita de serviços financeiros, como o cartão C&A e empréstimos aos clientes.',
    'cmig': 'A Cemig é uma empresa integrada de energia controlada pelo governo de Minas Gerais. Atua em distribuição de '
            'energia, com uma das maiores redes do país, em geração (principalmente hidrelétricas), transmissão e '
            'comercialização de energia no mercado livre, além da distribuição de gás natural pela Gasmig. A '
            'distribuição é o maior negócio e tem tarifas reguladas pela ANEEL.',
    'cple': 'A Copel é uma empresa integrada de energia do Paraná que virou uma corporação sem controlador definido após a '
            'privatização em 2023. Atua em geração (hidrelétricas e eólicas), transmissão, distribuição de energia para '
            'praticamente todo o Paraná e comercialização no mercado livre. A distribuição tem tarifas reguladas pela '
            'ANEEL, e a geração vende energia em contratos de longo prazo.',
    'egie': 'A Engie Brasil Energia é a maior geradora privada de energia do Brasil e é controlada pelo grupo francês '
            'Engie. Tem usinas hidrelétricas, eólicas e solares e vende energia em contratos de longo prazo para '
            'distribuidoras e grandes consumidores. Também atua em transmissão de energia e tem participação na TAG, '
            'dona de uma grande malha de gasodutos.',
    'embj': 'A Embraer é a fabricante brasileira de aviões e a terceira maior do mundo em aviação comercial. Atua em quatro '
            'frentes: jatos comerciais de até 150 assentos (família E-Jets E2), jatos executivos (Phenom e Praetor), '
            'defesa e segurança (cargueiro KC-390 Millennium e Super Tucano) e serviços e suporte. Também controla a Eve, '
            'que desenvolve aeronaves elétricas de pouso vertical (eVTOL). A maior parte da receita é em dólar.',
    'enev': 'A Eneva é a maior operadora privada de gás natural em terra do Brasil e integra a produção de gás com a '
            'geração de energia elétrica: extrai gás nas bacias do Parnaíba (MA) e do Amazonas e o queima em usinas '
            'termelétricas próprias ao lado dos campos. Também tem térmicas a gás importado e a carvão, usinas solares e '
            'vende gás para indústrias. Boa parte da receita é fixa, vinda de contratos que pagam pela disponibilidade '
            'das térmicas.',
    'eqtl': 'A Equatorial é uma holding de infraestrutura que cresceu comprando distribuidoras de energia com problemas e '
            'melhorando sua operação. Tem distribuidoras no Maranhão, Pará, Piauí, Alagoas, Rio Grande do Sul, Amapá e '
            'Goiás, além de linhas de transmissão, geração renovável e saneamento. Desde 2024 é a acionista de '
            'referência da Sabesp. A maior parte da receita vem das tarifas de distribuição reguladas pela ANEEL.',
    'isae': 'A ISA Energia Brasil (antiga ISA CTEEP) é uma das maiores transmissoras de energia elétrica do Brasil e é '
            'controlada pela colombiana ISA. Opera linhas e subestações responsáveis pela transmissão de grande parte da '
            'energia consumida no estado de São Paulo e em outros estados. A receita vem da Receita Anual Permitida (RAP) '
            'das concessões, regulada pela ANEEL e corrigida pela inflação.',
    'klbn': 'A Klabin é a maior produtora e exportadora de papéis para embalagens do Brasil. Fabrica papelcartão, papel '
            'kraftliner, embalagens de papelão ondulado e sacos industriais, além de celulose de fibra curta, de fibra '
            'longa e fluff. Tem florestas próprias de pinus e eucalipto no Paraná e em Santa Catarina, o que reduz o custo '
            'da madeira, e vende tanto no Brasil quanto no exterior.',
    'lren': 'A Lojas Renner é a maior varejista de moda do Brasil. Vende roupas, calçados, acessórios e beleza pelas lojas '
            'Renner e Youcom no Brasil, no Uruguai e na Argentina, e pelo e-commerce. Desenvolve as próprias coleções e '
            'controla a cadeia de suprimentos. Também tem a Realize, sua financeira, que oferece cartão de crédito e '
            'empréstimos aos clientes.',
    'mils': 'A Mills é a maior empresa de locação de plataformas elevatórias de trabalho do Brasil, equipamentos usados em '
            'construção, indústria, logística e manutenção para trabalho em altura. Também aluga máquinas pesadas da '
            'chamada linha amarela (escavadeiras, tratores e caminhões) e vende equipamentos usados. A receita vem '
            'principalmente da locação, com contratos de curto e médio prazo.',
    'petr': 'A Petrobras é a maior empresa do Brasil e é controlada pela União. Explora e produz petróleo e gás natural, '
            'principalmente nos campos do pré-sal, onde tem custos de extração baixos, e é dona da maior parte do parque de '
            'refino do país. A receita vem da venda de derivados (diesel, gasolina, querosene de aviação, GLP) no Brasil e '
            'da exportação de petróleo, e acompanha o preço internacional do petróleo e o câmbio.',
    'prio': 'A PRIO (antiga PetroRio) é a maior petroleira independente do Brasil. Sua estratégia é comprar campos maduros '
            'de petróleo no mar, principalmente na Bacia de Campos (como Frade, Albacora Leste e Peregrino), e aumentar a '
            'produção com custo de extração baixo. Quase todo o petróleo é exportado, então a receita é em dólar e '
            'acompanha o preço do Brent.',
    'radl': 'A Raia Drogasil (RD Saúde) é a maior rede de farmácias do Brasil, com milhares de lojas das bandeiras Droga Raia '
            'e Drogasil espalhadas pelo país. Vende medicamentos de marca, genéricos e de especialidade, além de produtos de '
            'higiene, beleza e marcas próprias, nas lojas e no digital. A escala dá poder de compra junto à indústria '
            'farmacêutica, e a empresa vem ampliando serviços de saúde.',
    'rani': 'A Irani Papel e Embalagem fabrica papel para embalagens e embalagens de papelão ondulado, com fábricas em '
            'Santa Catarina, no Rio Grande do Sul e em Minas Gerais. Usa papel reciclado e madeira de florestas próprias '
            'de pinus e eucalipto, o que reduz custos e emissões. Vende principalmente para indústrias de alimentos, '
            'bebidas e bens de consumo no Brasil.',
    'rent': 'A Localiza&Co é a maior locadora de veículos da América Latina, ampliada pela fusão com a Unidas em 2022. Atua '
            'em aluguel de carros para pessoas, empresas e motoristas de aplicativo, em gestão e terceirização de frotas e '
            'em carro por assinatura. Renova a frota com frequência e revende os carros usados na rede própria Seminovos '
            'Localiza, que também é uma fonte relevante de receita.',
    'sbfg': 'O Grupo SBF é dono da Centauro, a maior varejista de artigos esportivos do Brasil, com lojas físicas e '
            'e-commerce. Também controla a Fisia, distribuidora exclusiva dos produtos da Nike no Brasil, que vende para '
            'lojas multimarcas e diretamente ao consumidor pelas lojas e pelo site da Nike. A receita vem do varejo da '
            'Centauro e da distribuição da Nike.',
    'suzb': 'A Suzano é a maior produtora de celulose de eucalipto do mundo. Tem fábricas e florestas próprias no Brasil e '
            'exporta a maior parte da celulose para Ásia, Europa e América do Norte, onde ela vira papel higiênico, papéis '
            'e embalagens; por isso, a receita é atrelada ao dólar e ao preço internacional da celulose. Também produz papéis '
            '(imprimir e escrever, papelcartão) e papel higiênico e guardanapos (tissue).',
    'taee': 'A Taesa é uma das maiores transmissoras de energia elétrica do Brasil e é controlada pela Cemig e pela '
            'colombiana ISA. Opera linhas de transmissão em diversos estados por meio de concessões de longo prazo. A receita '
            'vem da Receita Anual Permitida (RAP), definida em leilão e corrigida pela inflação, o que dá alta '
            'previsibilidade de caixa e permite pagar dividendos elevados.',
    'vale': 'A Vale é uma das maiores mineradoras do mundo e uma das maiores produtoras de minério de ferro e pelotas, com '
            'minas no Pará (Carajás) e em Minas Gerais. Também produz níquel e cobre pela Vale Base Metals. Exporta a maior '
            'parte da produção, principalmente para siderúrgicas da China, então a receita é em dólar e acompanha o preço '
            'internacional do minério.',
    'viva': 'A Vivara é a maior rede de joalherias do Brasil. Vende joias e relógios pela marca Vivara, mais sofisticada, e '
            'pela Life, linha de prata e acessórios mais acessível, em lojas próprias em shoppings, quiosques e e-commerce. '
            'Tem fábrica própria em Manaus, na Zona Franca, o que permite controlar o design e os custos de produção.',
    'vulc': 'A Vulcabras é a maior fabricante de calçados esportivos do Brasil. Produz e vende tênis e roupas da marca própria '
            'Olympikus e das marcas Mizuno e Under Armour, que tem licença para fabricar e vender no Brasil. Tem fábricas no '
            'Ceará e na Bahia e vende para lojas de calçados e artigos esportivos e diretamente ao consumidor pelo '
            'e-commerce.',
    'wege': 'A WEG é uma multinacional brasileira de equipamentos elétricos e uma das maiores fabricantes de motores elétricos '
            'do mundo. Também produz geradores, transformadores, aerogeradores, painéis e inversores solares, automação '
            'industrial e tintas. Tem fábricas em vários países, e cerca de metade da receita vem do exterior.',
}

# ---------------------------------------------------------------------------
# Paleta (modo escuro com alto contraste; 16 cores distintas por série)
# ---------------------------------------------------------------------------
PALETA = {
    'light': {
        'serie': [
            '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948',
            '#0097a7', '#8d6e63', '#7cb342', '#ab47bc', '#ff7043', '#5c6bc0', '#26a69a', '#c0ca33',
        ],
        'texto': '#0b0b0b',
        'texto_2': '#52514e',
        'grade': '#e5e4e0',
        'positivo': '#2a78d6',
        'verde': '#1baf7a',
        'negativo': '#e34948',
        'neutro': '#8f8e88',
        'hover_bg': '#ffffff',
        'hover_borda': '#d0d7de',
    },
    'dark': {
        'serie': [
            '#3987e5', '#e87040', '#1fbf85', '#e0a100', '#df6c98', '#2ea043', '#9b8ff0', '#f06a6a',
            '#26c6da', '#bcaaa4', '#9ccc65', '#ce93d8', '#ff8a65', '#7986cb', '#4db6ac', '#dce775',
        ],
        'texto': '#f0f3f6',
        'texto_2': '#b1bac4',
        'grade': '#262c36',
        'positivo': '#3987e5',
        'verde': '#1fbf85',
        'negativo': '#f06a6a',
        'neutro': '#8b949e',
        'hover_bg': '#161b22',
        'hover_borda': '#30363d',
    },
}

PLOTLY_CONFIG = {
    'displaylogo': False,
    'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
}

MAX_ATIVOS_HISTOGRAMA = 34


@dataclass(frozen=True)
class Metrica:
    """Metadados de um indicador: rótulo, unidade, escala e semântica de variação."""

    label: str
    tipo: str          # 'brl' (R$ bi) | 'pct' | 'x' (múltiplo) | 'rs' (R$ por ação)
    divisor: float = 1.0
    ajuda: str = ''
    delta_color: str = 'normal'  # normal | inverse | off

    @property
    def unidade(self) -> str:
        return {'brl': 'R$ bi', 'pct': '%', 'x': 'x', 'rs': 'R$'}[self.tipo]


MIL = 1e6      # R$ mil -> R$ bilhões
UNI = 1e9      # R$      -> R$ bilhões

# Colunas com sufixo `_acum` aparecem só nos arquivos trimestrais (acumulado no ano);
# `_nao_acum` é o valor do trimestre isolado. Nem toda empresa tem todas as colunas.
METRICAS = {
    'valor_mercado': Metrica('Valor de mercado', 'brl', UNI, 'Preço de fechamento x total de ações'),
    'lpa': Metrica('LPA', 'rs', 1, 'Lucro por ação'),
    'lpa_acum': Metrica('LPA acumulado', 'rs', 1, 'Lucro por ação acumulado no ano'),
    'vpa': Metrica('VPA', 'rs', 1, 'Valor patrimonial por ação'),
    'p/l': Metrica('P/L', 'x', 1, 'Preço sobre lucro', 'off'),
    'l/p': Metrica('L/P (earnings yield)', 'pct', 1, 'Lucro sobre preço'),
    'p/vp': Metrica('P/VP', 'x', 1, 'Preço sobre valor patrimonial', 'off'),
    'ev_ebitda': Metrica('EV/EBITDA', 'x', 1, 'Enterprise value sobre EBITDA', 'off'),
    'ebitda': Metrica('EBITDA', 'brl', MIL),
    'ebitda_acum': Metrica('EBITDA acumulado', 'brl', MIL, 'Acumulado no ano'),
    'divida_bruta': Metrica('Dívida bruta', 'brl', MIL, delta_color='inverse'),
    'caixa_total': Metrica('Caixa total', 'brl', MIL),
    'divida_liquida': Metrica('Dívida líquida', 'brl', MIL, delta_color='inverse'),
    'dl_ebitda': Metrica('Dívida líquida / EBITDA', 'x', 1, 'Menor alavancagem indica menor risco financeiro', 'inverse'),
    'dl_pl': Metrica('Dívida líquida / PL', 'x', 1, delta_color='inverse'),
    'margem_liquida': Metrica('Margem líquida', 'pct', 1),
    'roe': Metrica('ROE', 'pct', 1, 'Retorno sobre o patrimônio líquido'),
    'roic': Metrica('ROIC', 'pct', 1, 'Retorno sobre o capital investido'),
    'proventos': Metrica('Proventos', 'brl', MIL, 'Dividendos + JCP'),
    'payout': Metrica('Payout', 'pct', 1, 'Proventos sobre lucro líquido', 'off'),
    'buyback': Metrica('Recompra de ações', 'brl', MIL),
    'buyback_nao_acum': Metrica('Recompra de ações no trimestre', 'brl', MIL),
    'fco': Metrica('Fluxo de caixa operacional', 'brl', MIL),
    'fci': Metrica('Fluxo de caixa de investimento', 'brl', MIL, delta_color='off'),
    'fcf': Metrica('Fluxo de caixa de financiamento', 'brl', MIL, delta_color='off'),
    'fco_nao_acum': Metrica('FCO no trimestre', 'brl', MIL, 'Fluxo de caixa operacional'),
    'fci_nao_acum': Metrica('FCI no trimestre', 'brl', MIL, 'Fluxo de caixa de investimento', 'off'),
    'fcf_nao_acum': Metrica('FCF no trimestre', 'brl', MIL, 'Fluxo de caixa de financiamento', 'off'),
    'fco_acum': Metrica('FCO acumulado', 'brl', MIL, 'Acumulado no ano'),
    'fci_acum': Metrica('FCI acumulado', 'brl', MIL, 'Acumulado no ano', 'off'),
    'fcf_acum': Metrica('FCF acumulado', 'brl', MIL, 'Acumulado no ano', 'off'),
    'capex': Metrica('Capex', 'brl', MIL, delta_color='off'),
    'capex_acum': Metrica('Capex acumulado', 'brl', MIL, 'Acumulado no ano', 'off'),
    'capex_1': Metrica('Capex (conta 1)', 'brl', MIL, 'Conta que compõe o capex', 'off'),
    'capex_2': Metrica('Capex (conta 2)', 'brl', MIL, 'Conta que compõe o capex', 'off'),
    'capex_3': Metrica('Capex (conta 3)', 'brl', MIL, 'Conta que compõe o capex', 'off'),
    'capex_4': Metrica('Capex (conta 4)', 'brl', MIL, 'Conta que compõe o capex', 'off'),
    'net_capex': Metrica('Net capex', 'brl', MIL, 'Capex menos depreciação', 'off'),
    'rd': Metrica('P&D', 'brl', MIL, delta_color='off'),
    'rd_acum': Metrica('P&D acumulado', 'brl', MIL, 'Acumulado no ano', 'off'),
    'rd_nao_acum': Metrica('P&D no trimestre', 'brl', MIL, delta_color='off'),
    'adjusted_net_capex': Metrica('Net capex ajustado', 'brl', MIL, 'Net capex mais P&D', 'off'),
    'free_cash_flow': Metrica('Free cash flow', 'brl', MIL),
    'fcfe': Metrica('FCFE', 'brl', MIL, 'Fluxo de caixa do acionista'),
    'fcff': Metrica('FCFF', 'brl', MIL, 'Fluxo de caixa da firma'),
    'working_capital': Metrica('Capital de giro', 'brl', MIL, delta_color='off'),
    'change_in_non_cash_wc': Metrica('Variação do capital de giro', 'brl', MIL, delta_color='off'),
    'change_in_non_cash_wc_acum': Metrica('Variação do capital de giro acumulada', 'brl', MIL,
                                          'Acumulado no ano', 'off'),
    'reinvestment_rate': Metrica('Taxa de reinvestimento', 'pct', 0.01, 'Reinvestimento sobre NOPAT', 'off'),
    'effective_tax_rate': Metrica('Alíquota efetiva de IR', 'pct', 0.01, delta_color='inverse'),
    # Calculados na comparação entre empresas (não existem nos CSVs)
    'free_cash_flow_yield': Metrica('Free cash flow yield', 'pct', 1, 'Free cash flow sobre valor de mercado'),
    'dpa': Metrica('DPA', 'rs', 1, 'Dividendo por ação (payout x LPA)'),
}


# Indicadores da comparação entre empresas: coluna -> sentido do "melhor".
# Mesmos indicadores do app dos EUA, exceto margem bruta, operacional e EBITDA e o
# adjusted free cash flow, que dependem de receita/SBC (ausentes nos CSVs da CVM).
RANKING = {
    'valor_mercado': 'maior',
    'l/p': 'maior',
    'p/l': 'menor',
    'ev_ebitda': 'menor',
    'roe': 'maior',
    'roic': 'maior',
    'margem_liquida': 'maior',
    'fco': 'maior',
    'free_cash_flow': 'maior',
    'free_cash_flow_yield': 'maior',
    'dpa': 'maior',
    'buyback': 'maior',
    'dl_ebitda': 'menor',
    'dl_pl': 'menor',
}
CATEGORIAS_RANKING = {
    'Todos': list(RANKING),
    'Valuation': ['valor_mercado', 'p/l', 'l/p', 'ev_ebitda'],
    'Rentabilidade': ['roe', 'roic', 'margem_liquida'],
    'Caixa': ['fco', 'free_cash_flow', 'free_cash_flow_yield'],
    'Proventos': ['dpa', 'buyback'],
    'Endividamento': ['dl_ebitda', 'dl_pl'],
}

# Múltiplos que não fazem sentido com numerador/denominador negativo (prejuízo,
# EBITDA negativo): a empresa vai para o fim do ranking com uma barra cinza
# "prejuízo / n.d." em vez de aparecer como "a mais barata".
SO_POSITIVOS = ('p/l', 'ev_ebitda')
# Margens negativas também vão para o fim, com a barra cinza "margem negativa".
MARGENS = ('margem_liquida',)
# Nos arquivos trimestrais estas colunas só existem como valor do trimestre isolado.
TRIMESTRE_ISOLADO = {'fco': 'fco_nao_acum', 'buyback': 'buyback_nao_acum'}


def _mtime_seguro(caminho: Path) -> float:
    try:
        return caminho.stat().st_mtime
    except OSError:
        return 0.0


def _cor_serie(cores: dict, indice: int) -> str:
    serie = cores['serie']
    return serie[indice % len(serie)]


def _importar_yfinance():
    import yfinance as yf

    yf.cache.set_cache_location(str(Path(tempfile.gettempdir()) / 'analise-fundamentalista-yfinance'))
    return yf


def exibir_grafico(fig: go.Figure, *, key: str | None = None) -> None:
    cores_escuro = PALETA['dark']
    fig.update_layout(
        hoverlabel={
            'bgcolor': cores_escuro['hover_bg'],
            'bordercolor': cores_escuro['hover_borda'],
            'font': {'color': cores_escuro['texto'], 'size': 12},
        }
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width='stretch', theme='streamlit', config=PLOTLY_CONFIG, key=key)


# ---------------------------------------------------------------------------
# Catálogo de arquivos
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def mapear(raiz: str) -> dict[str, dict[str, dict[str, str]]]:
    """Varre `<raiz>/<setor>/<ticker>/` e devolve {setor: {TICKER: {tipo: caminho}}}."""
    catalogo: dict[str, dict[str, dict[str, str]]] = {}
    for csv in sorted(Path(raiz).glob('*/*/*_indicadores_*.csv')):
        tipo = csv.stem.rsplit('_', 1)[-1].lower()             # anual | trimestral
        setor, ticker = csv.parent.parent.name, csv.parent.name.upper()
        catalogo.setdefault(setor, {}).setdefault(ticker, {})[tipo] = str(csv)
    return catalogo


def nome_setor(setor: str) -> str:
    """Rótulo legível do setor a partir do nome da pasta."""
    return SETORES.get(setor, setor.replace('-', ' ').capitalize())


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def carregar(caminho: str, mtime: float) -> pd.DataFrame:  # noqa: ARG001
    """Lê o CSV de indicadores e ordena por período (`mtime` invalida o cache)."""
    df = pd.read_csv(caminho, sep=';', decimal='.')
    if df.empty or 'dt_refer' not in df.columns:
        return pd.DataFrame(columns=['dt_refer', 'periodo'])
    df['dt_refer'] = pd.to_datetime(df['dt_refer'], errors='coerce')
    df = df.dropna(subset=['dt_refer']).sort_values('dt_refer').reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=['dt_refer', 'periodo'])
    eh_trimestral = (
        Path(caminho).stem.lower().endswith('_trimestral')
        or df['dt_refer'].dt.year.duplicated().any()
    )
    if eh_trimestral:
        df['periodo'] = (df['dt_refer'].dt.year.astype(str) + 'T'
                         + df['dt_refer'].dt.quarter.astype(str))
    else:
        df['periodo'] = df['dt_refer'].dt.strftime('%Y')
    return df


def escala(df: pd.DataFrame, coluna: str) -> pd.Series:
    """Série do indicador já convertida para a unidade de exibição."""
    return pd.to_numeric(df[coluna], errors='coerce') / METRICAS[coluna].divisor


def comparativo(catalogo: dict, tipo: str, setores_sel: list, periodo: str | None) -> pd.DataFrame:
    """Uma linha por empresa com os indicadores do ranking, já na unidade de exibição.

    Com `periodo=None` usa o último período de cada empresa; caso contrário usa a
    linha daquele período (empresas que não o têm ficam de fora).
    """
    registros = []
    for setor in setores_sel:
        for ticker_, tipos_ in sorted(catalogo.get(setor, {}).items()):
            caminho = tipos_.get(tipo)
            if not caminho:
                continue
            try:
                d = carregar(caminho, _mtime_seguro(Path(caminho)))
            except (OSError, ValueError, pd.errors.EmptyDataError):
                continue
            if d.empty:
                continue
            if periodo is None:
                linha = d.iloc[-1]
            else:
                recorte = d[d['periodo'] == periodo]
                if recorte.empty:
                    continue
                linha = recorte.iloc[-1]

            def bruto(col: str, d=d, linha=linha) -> float:
                col = col if col in d.columns else TRIMESTRE_ISOLADO.get(col, col)
                return float(pd.to_numeric(linha[col], errors='coerce')) if col in d.columns else float('nan')

            registro = {'Empresa': ticker_, 'Setor': nome_setor(setor), 'Período': linha['periodo']}
            for col in RANKING:
                registro[col] = bruto(col) / METRICAS[col].divisor
            # Free cash flow (R$ mil) sobre valor de mercado (R$); DPA = payout (%) x LPA
            valor_mercado = bruto('valor_mercado')
            registro['free_cash_flow_yield'] = (
                bruto('free_cash_flow') * 1000 / valor_mercado * 100
                if pd.notna(valor_mercado) and valor_mercado > 0 else float('nan')
            )
            registro['dpa'] = bruto('payout') / 100 * bruto('lpa')
            registros.append(registro)
    return pd.DataFrame(registros, columns=['Empresa', 'Setor', 'Período', *RANKING])


def periodos_do_catalogo(catalogo: dict, tipo: str, setores_sel: list) -> list[str]:
    """Períodos presentes em pelo menos uma empresa, do mais recente para o mais antigo."""
    todos: set[str] = set()
    for setor in setores_sel:
        for tipos_ in catalogo.get(setor, {}).values():
            caminho = tipos_.get(tipo)
            if not caminho:
                continue
            try:
                df_empresa = carregar(caminho, _mtime_seguro(Path(caminho)))
            except (OSError, ValueError, pd.errors.EmptyDataError):
                continue
            todos.update(df_empresa['periodo'].dropna())
    return sorted(todos, reverse=True)


def numero(valor: float) -> str:
    """Número no padrão pt-BR (milhar com ponto, decimal com vírgula)."""
    if valor is None or pd.isna(valor):
        return '—'
    return f'{valor:,.2f}'.replace(',', '@').replace('.', ',').replace('@', '.')


def fmt(valor: float, tipo: str) -> str:
    """Formata um número com a unidade do indicador (hover, KPIs)."""
    texto = numero(valor)
    if texto == '—':
        return texto
    return {'brl': f'R$ {texto} bi', 'pct': f'{texto}%', 'x': f'{texto}x', 'rs': f'R$ {texto}'}[tipo]


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def _layout(fig: go.Figure, cores: dict, titulo: str, unidade: str, n_series: int) -> go.Figure:
    margem_inferior = 58 if n_series >= 2 else 16
    fig.update_layout(
        title={'text': titulo, 'font': {'size': 15, 'color': cores['texto']}, 'x': 0, 'xanchor': 'left'},
        height=370,
        margin={'l': 8, 'r': 48, 't': 54, 'b': margem_inferior},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores['texto_2'], 'size': 12},
        hovermode='x unified',
        showlegend=n_series >= 2,
        legend={'orientation': 'h', 'yanchor': 'top', 'y': -0.2, 'xanchor': 'left', 'x': 0,
                'bgcolor': 'rgba(0,0,0,0)', 'font': {'color': cores['texto_2']}},
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=cores['grade'], tickcolor=cores['grade'],
                     ticks='outside', type='category')
    fig.update_yaxes(showgrid=True, gridcolor=cores['grade'], zeroline=True,
                     zerolinecolor=cores['grade'], zerolinewidth=1,
                     title={'text': unidade, 'font': {'size': 11, 'color': cores['texto_2']}})
    return fig


def linhas(df: pd.DataFrame, colunas: list, titulo: str, cores: dict) -> go.Figure:
    """Séries temporais de indicadores que compartilham a mesma unidade."""
    fig = go.Figure()
    for i, col in enumerate(colunas):
        m, y = METRICAS[col], escala(df, col)
        cor = _cor_serie(cores, i)
        fig.add_trace(go.Scatter(
            x=df['periodo'], y=y, name=m.label, mode='lines+markers',
            line={'color': cor, 'width': 2.2},
            marker={'size': 7, 'color': cor},
            hovertemplate=f'{m.label}: %{{customdata}}<extra></extra>',
            customdata=[fmt(v, m.tipo) for v in y],
        ))
        validos = y.dropna()
        if len(colunas) == 1 and not validos.empty:            # rótulo direto só no último ponto
            # em eixo 'category' a anotação usa o índice da categoria, não o rótulo
            fig.add_annotation(x=int(df.index.get_loc(validos.index[-1])), y=float(validos.iloc[-1]),
                               text=numero(validos.iloc[-1]), showarrow=False,
                               xanchor='left', xshift=8, font={'size': 11, 'color': cores['texto_2']})
    return _layout(fig, cores, titulo, METRICAS[colunas[0]].unidade, len(colunas))


def barras(df: pd.DataFrame, colunas: list, titulo: str, cores: dict) -> go.Figure:
    """Barras por período; com uma única série, a cor codifica o sinal."""
    fig = go.Figure()
    uma_serie = len(colunas) == 1
    rotular = uma_serie and len(df) <= 12
    for i, col in enumerate(colunas):
        m, y = METRICAS[col], escala(df, col)
        cor = ([cores['positivo'] if v >= 0 else cores['negativo'] for v in y.fillna(0)]
               if uma_serie else _cor_serie(cores, i))
        fig.add_trace(go.Bar(
            x=df['periodo'], y=y, name=m.label,
            marker={'color': cor, 'line': {'width': 0}},
            text=[numero(v) for v in y] if rotular else None,
            textposition='outside', textfont={'size': 11, 'color': cores['texto_2']},
            cliponaxis=False,
            hovertemplate=f'{m.label}: %{{customdata}}<extra></extra>',
            customdata=[fmt(v, m.tipo) for v in y],
        ))
    fig.update_layout(barmode='group')
    return _layout(fig, cores, titulo, METRICAS[colunas[0]].unidade, len(colunas))


def ranking_barras(dados: pd.DataFrame, col: str, cores: dict, destaque: str) -> go.Figure:
    """Barras horizontais das empresas ordenadas do melhor para o pior no indicador."""
    m = METRICAS[col]
    # Valores fora do ranking ficam no fim, com uma barra cinza curta e um rótulo:
    # P/L e EV/EBITDA zero, negativo (prejuízo) ou ausente; margens negativas.
    excluidas, rotulo, explicacao = dados.iloc[0:0], '', ''
    if col in SO_POSITIVOS:
        valido = dados[col] > 0
        excluidas = dados[~valido].sort_values('Empresa')
        s = dados[valido].copy()
        rotulo, explicacao = 'prejuízo / n.d.', 'não calculado (prejuízo ou dado ausente)'
    elif col in MARGENS:
        s = dados.dropna(subset=[col])
        excluidas = s[s[col] < 0].sort_values(col, ascending=False)
        s = s[s[col] >= 0].copy()
        rotulo, explicacao = 'margem negativa', 'margem negativa'
    else:
        s = dados.dropna(subset=[col]).copy()
    s = s.sort_values(col, ascending=RANKING[col] == 'menor').reset_index(drop=True)

    sentido = 'menor é melhor' if RANKING[col] == 'menor' else 'maior é melhor'
    fig = go.Figure(go.Bar(
        x=s[col], y=s['Empresa'], orientation='h',
        marker={'color': [cores['serie'][0] if e == destaque else cores['neutro']
                          for e in s['Empresa']], 'line': {'width': 0}},
        text=[numero(v) for v in s[col]], textposition='outside',
        textfont={'size': 11, 'color': cores['texto_2']}, cliponaxis=False,
        customdata=s[['Setor', 'Período']].values,
        hovertemplate=('<b>%{y}</b><br>' + m.label + ': %{text}'
                       '<br>%{customdata[0]} · %{customdata[1]}<extra></extra>'),
    ))
    if not excluidas.empty:
        comprimento = s[col].max() * 0.06 if not s.empty and s[col].max() > 0 else 1
        # Nas margens o valor real vai junto no hover; em P/L e EV/EBITDA ele não tem significado.
        valores = [f' ({numero(v)}%)' if col in MARGENS else '' for v in excluidas[col]]
        fig.add_trace(go.Bar(
            x=[comprimento] * len(excluidas), y=excluidas['Empresa'], orientation='h',
            marker={'color': [cores['serie'][0] if e == destaque else cores['neutro']
                              for e in excluidas['Empresa']], 'opacity': 0.35, 'line': {'width': 0}},
            text=[rotulo] * len(excluidas), textposition='outside',
            textfont={'size': 11, 'color': cores['texto_2']}, cliponaxis=False,
            customdata=np.column_stack([excluidas[['Setor', 'Período']].values, valores]),
            hovertemplate=('<b>%{y}</b><br>' + m.label + ': ' + explicacao + '%{customdata[2]}'
                           '<br>%{customdata[0]} · %{customdata[1]}<extra></extra>'),
        ))
    fig.update_layout(
        title={'text': f'{m.label} · {sentido}', 'font': {'size': 15, 'color': cores['texto']},
               'x': 0, 'xanchor': 'left'},
        height=max(260, 26 * (len(s) + len(excluidas)) + 90),
        margin={'l': 8, 'r': 64, 't': 52, 'b': 16},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores['texto_2'], 'size': 12},
        showlegend=False, bargap=0.3,
    )
    fig.update_xaxes(showgrid=True, gridcolor=cores['grade'], zeroline=True,
                     zerolinecolor=cores['grade'], zerolinewidth=1,
                     title={'text': m.unidade, 'font': {'size': 11, 'color': cores['texto_2']}})
    fig.update_yaxes(type='category', autorange='reversed', showgrid=False,
                     linecolor=cores['grade'], tickfont={'size': 11},
                     categoryorder='array', categoryarray=[*s['Empresa'], *excluidas['Empresa']])
    return fig


def bloco(df: pd.DataFrame, cores: dict, graficos: list, *, prefixo_chave: str = '') -> None:
    """Renderiza em duas colunas os gráficos da aba que têm dados no arquivo."""
    graficos = [g for g in graficos if g[1]]
    if not graficos:
        st.info('Nenhum indicador desta seção está disponível neste arquivo.')
        return
    for i in range(0, len(graficos), 2):
        par = graficos[i:i + 2]
        colunas_st = st.columns(2) if len(par) == 2 else [st.container()]
        for coluna, (desenhar, colunas, titulo) in zip(colunas_st, par):
            with coluna:
                with st.container(border=True):
                    exibir_grafico(desenhar(df, colunas, titulo, cores), key=f'{prefixo_chave}{titulo}')


def normalizar_ticker_b3(ticker: object) -> str:
    """Converte um ticker digitado pelo usuário para o formato exibido na B3."""
    codigo = str(ticker).strip().upper()
    return codigo.removesuffix('.SA')


def ticker_b3_sugerido(codigo_base: str) -> str:
    """Retorna o ticker completo do código-base presente no diretório de indicadores."""
    codigo = codigo_base.strip().lower()
    return TICKERS_B3.get(codigo, f'{codigo.upper()}.SA')


def ticker_yahoo(ticker: str) -> str:
    """Adiciona o sufixo da B3 exigido pelo Yahoo Finance."""
    return ticker if ticker.startswith('^') or ticker.endswith('.SA') else f'{ticker}.SA'


@st.cache_data(ttl=3600, show_spinner=False)
def carregar_precos_fechamento(tickers: tuple[str, ...], periodo: str) -> pd.DataFrame:
    """Baixa os fechamentos ajustados da B3 em uma única consulta."""
    if not tickers:
        return pd.DataFrame()
    yf = _importar_yfinance()
    yahoo_tickers = tuple(ticker_yahoo(ticker) for ticker in tickers)
    try:
        dados = yf.download(list(yahoo_tickers), period=periodo, interval='1d', auto_adjust=True,
                            multi_level_index=False, progress=False)
    except (KeyError, RequestsError, ValueError, YFException):
        return pd.DataFrame(columns=list(tickers))

    if dados.empty:
        return pd.DataFrame(columns=list(tickers))
    if isinstance(dados.columns, pd.MultiIndex):
        if 'Close' in dados.columns.get_level_values(0):
            fechamento = dados['Close']
        elif 'Close' in dados.columns.get_level_values(1):
            fechamento = dados.xs('Close', axis=1, level=1)
        else:
            return pd.DataFrame(columns=list(tickers))
    else:
        if 'Close' not in dados.columns:
            return pd.DataFrame(columns=list(tickers))
        fechamento = dados['Close']

    if isinstance(fechamento, pd.Series):
        fechamento = fechamento.to_frame(name=yahoo_tickers[0])
    fechamento = fechamento.reindex(columns=list(yahoo_tickers))
    return fechamento.rename(columns=dict(zip(yahoo_tickers, tickers))).dropna(how='all').dropna(how='all', axis=1)


def linhas_mercado(dados: pd.DataFrame, titulo: str, unidade: str, cores: dict,
                   formato: str = 'brl') -> go.Figure:
    """Desenha linhas de mercado com o mesmo estilo do painel fundamentalista."""
    fig = go.Figure()
    for indice, ticker_ in enumerate(dados.columns):
        valores = dados[ticker_]
        cor = _cor_serie(cores, indice)
        texto_hover = ([f'{valor:.2%}' if pd.notna(valor) else '—' for valor in valores]
                       if formato == 'pct'
                       else [f'R$ {numero(valor)}' if pd.notna(valor) else '—' for valor in valores])
        fig.add_trace(go.Scatter(
            x=dados.index, y=valores, name=ticker_, mode='lines',
            line={'color': cor, 'width': 2},
            hovertemplate=f'<b>{ticker_}</b>: %{{customdata}}<extra></extra>',
            customdata=texto_hover,
        ))
    fig = _layout(fig, cores, titulo, unidade, len(dados.columns))
    fig.update_xaxes(type='date')
    if formato == 'pct':
        fig.update_yaxes(tickformat='.0%')
    return fig


def grafico_retornos_logaritmicos(precos: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Exibe, por ação, histograma e linha dos retornos logarítmicos diários."""
    if len(precos.columns) > MAX_ATIVOS_HISTOGRAMA:
        return None
    retornos = np.log(precos / precos.shift(1))
    retornos = retornos.dropna(how='all')
    if retornos.empty:
        return None

    titulos = [item for ticker_ in retornos.columns for item in (ticker_, '')]
    fig = make_subplots(rows=len(retornos.columns), cols=2, subplot_titles=titulos, vertical_spacing=0.03)
    for indice, ticker_ in enumerate(retornos.columns, start=1):
        serie = retornos[ticker_].dropna()
        if serie.empty:
            continue
        cor = _cor_serie(cores, indice - 1)
        fig.add_trace(go.Histogram(x=serie, nbinsx=150, histnorm='probability density', marker_color=cor),
                      row=indice, col=1)
        if serie.nunique() > 1:
            media, desvio = norm.fit(serie)
            valores_x = np.linspace(serie.min(), serie.max(), 100)
            fig.add_trace(go.Scatter(x=valores_x, y=norm.pdf(valores_x, media, desvio), mode='lines',
                                     line={'color': cores['negativo'], 'width': 1}, showlegend=False),
                          row=indice, col=1)
        fig.add_vline(x=0, line={'color': cores['negativo'], 'width': 1}, row=indice, col=1)
        fig.add_trace(go.Scatter(x=serie.index, y=serie, mode='lines', line={'color': cor, 'width': 1.5},
                                 showlegend=False), row=indice, col=2)
        fig.add_hline(y=0, line={'color': cores['negativo'], 'width': 1}, row=indice, col=2)

    fig.update_layout(
        title={'text': 'Histogramas e série temporal dos retornos logarítmicos',
               'font': {'size': 15, 'color': cores['texto']}, 'x': 0, 'xanchor': 'left'},
        height=max(420, 360 * len(retornos.columns)), margin={'l': 8, 'r': 24, 't': 64, 'b': 16},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores['texto_2'], 'size': 12},
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor=cores['grade'])
    fig.update_yaxes(showgrid=True, gridcolor=cores['grade'], zeroline=False)
    return fig


def coeficiente_hurst(serie: pd.Series) -> float:
    """Calcula o expoente de Hurst por regressão dos desvios das diferenças defasadas."""
    valores = serie.dropna().to_numpy(dtype=float)
    max_lag = min(100, len(valores) // 2)
    if max_lag < 3:
        return float('nan')
    lags = np.arange(2, max_lag)
    desvios = np.array([np.std(valores[lag:] - valores[:-lag]) for lag in lags])
    validos = desvios > 0
    if validos.sum() < 2:
        return float('nan')
    return float(np.polyfit(np.log(lags[validos]), np.log(desvios[validos]), 1)[0])


def tabela_risco_retorno(precos: pd.DataFrame, preco_mercado: pd.Series,
                         alpha: float = 0.05) -> pd.DataFrame:
    """Calcula beta, retorno e medidas de risco diárias de cada ação."""
    retorno_mercado = preco_mercado.dropna().pct_change().dropna()
    registros = []
    for ticker_ in precos.columns:
        serie = precos[ticker_].dropna()
        retornos = serie.pct_change().dropna()
        alinhados = pd.concat([retornos.rename('ativo'), retorno_mercado.rename('mercado')], axis=1).dropna()
        variancia_mercado = alinhados['mercado'].var()
        beta = (alinhados['ativo'].cov(alinhados['mercado']) / variancia_mercado
                if len(alinhados) > 1 and variancia_mercado else float('nan'))
        anos = (serie.index[-1] - serie.index[0]).days / 365.25 if len(serie) > 1 else 0
        cagr = (
            (serie.iloc[-1] / serie.iloc[0]) ** (1 / anos) - 1
            if anos > 0 and serie.iloc[0] > 0 and serie.iloc[-1] > 0
            else float('nan')
        )
        maior_drawdown = (serie / serie.cummax() - 1).min() if not serie.empty else float('nan')
        var = retornos.quantile(alpha) if not retornos.empty else float('nan')
        cvar = retornos[retornos <= var].mean() if pd.notna(var) else float('nan')
        var_t, cvar_t = float('nan'), float('nan')
        if len(retornos) >= 10:
            try:
                graus_liberdade, loc, escala_t = student_t.fit(retornos)
                quantil_t = student_t.ppf(alpha, graus_liberdade)
                var_t = loc + escala_t * quantil_t
                if graus_liberdade > 1:
                    cvar_t = (loc - escala_t * (graus_liberdade + quantil_t ** 2)
                              * student_t.pdf(quantil_t, graus_liberdade) / (alpha * (graus_liberdade - 1)))
            except (ValueError, RuntimeError, FloatingPointError):
                var_t, cvar_t = float('nan'), float('nan')
        registros.append({
            'Ação': ticker_, 'Beta': beta, 'Hurst': coeficiente_hurst(serie), 'CAGR': cagr * 100,
            'Maior drawdown': maior_drawdown * 100, 'VaR': var * 100, 'CVaR': cvar * 100,
            'VaR (student-t)': var_t * 100, 'CVaR (student-t)': cvar_t * 100,
        })
    return pd.DataFrame(registros)


def heatmap_retornos_anuais(precos: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Mostra o retorno de cada ano em uma matriz de ações e anos."""
    fechamentos_anuais = precos.resample('YE').last()
    retornos_anuais = (fechamentos_anuais.pct_change(fill_method=None).iloc[1:] * 100).dropna(how='all')
    if retornos_anuais.empty:
        return None
    matriz = retornos_anuais.T
    anos = [str(data.year) for data in matriz.columns]
    texto = [[f'{valor:.1f}%' if pd.notna(valor) else '' for valor in linha] for linha in matriz.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=matriz.to_numpy(), x=anos, y=matriz.index, text=texto, texttemplate='%{text}',
        colorscale=[[0, cores['negativo']], [0.5, cores['grade']], [1, cores['positivo']]], zmid=0,
        colorbar={'title': '%'}, hovertemplate='<b>%{y}</b><br>%{x}: %{z:.2f}%<extra></extra>',
    ))
    fig.update_layout(
        title={'text': 'Heatmap dos retornos anuais', 'font': {'size': 15, 'color': cores['texto']},
               'x': 0, 'xanchor': 'left'},
        height=max(260, 44 * len(matriz) + 145), margin={'l': 8, 'r': 64, 't': 56, 'b': 16},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores['texto_2'], 'size': 12},
    )
    fig.update_xaxes(side='bottom', type='category')
    fig.update_yaxes(type='category', autorange='reversed')
    return fig


def heatmap_correlacao(precos: pd.DataFrame, cores: dict) -> go.Figure | None:
    """Mostra a correlação dos retornos diários entre as ações selecionadas."""
    correlacao = precos.pct_change(fill_method=None).corr().dropna(how='all').dropna(how='all', axis=1)
    if correlacao.empty:
        return None
    texto = [[f'{valor:.2f}' if pd.notna(valor) else '' for valor in linha] for linha in correlacao.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=correlacao.to_numpy(), x=correlacao.columns, y=correlacao.index, text=texto, texttemplate='%{text}',
        colorscale=[[0, cores['negativo']], [0.5, cores['grade']], [1, cores['positivo']]],
        zmin=-1, zmax=1, zmid=0, colorbar={'title': 'Correlação'},
        hovertemplate='<b>%{y} × %{x}</b><br>Correlação: %{z:.2f}<extra></extra>',
    ))
    fig.update_layout(
        title={'text': 'Heatmap de correlação', 'font': {'size': 15, 'color': cores['texto']},
               'x': 0, 'xanchor': 'left'},
        height=max(300, 48 * len(correlacao) + 145), margin={'l': 8, 'r': 86, 't': 56, 'b': 16},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores['texto_2'], 'size': 12},
    )
    fig.update_xaxes(side='bottom', type='category')
    fig.update_yaxes(type='category', autorange='reversed')
    return fig


def grafico_risco_retorno(precos: pd.DataFrame, tabela: pd.DataFrame, cores: dict) -> go.Figure:
    """Relaciona volatilidade anualizada e CAGR das ações selecionadas."""
    volatilidade = precos.pct_change(fill_method=None).std() * np.sqrt(252) * 100
    dados = pd.DataFrame({
        'Ação': tabela['Ação'], 'Volatilidade anualizada': tabela['Ação'].map(volatilidade), 'CAGR': tabela['CAGR'],
    }).dropna()
    fig = go.Figure()
    for indice, linha in dados.reset_index(drop=True).iterrows():
        cor = _cor_serie(cores, indice)
        fig.add_trace(go.Scatter(
            x=[linha['Volatilidade anualizada']], y=[linha['CAGR']], mode='markers+text', name=linha['Ação'],
            text=[linha['Ação']], textposition='top center',
            marker={'size': 13, 'color': cor, 'line': {'color': cores['texto'], 'width': 1}},
            hovertemplate=(f"<b>{linha['Ação']}</b><br>Volatilidade anualizada: "
                           '%{x:.2f}%<br>CAGR: %{y:.2f}%<extra></extra>'),
        ))
    fig.update_layout(
        title={'text': 'Risco e retorno', 'font': {'size': 15, 'color': cores['texto']}, 'x': 0, 'xanchor': 'left'},
        height=430, margin={'l': 8, 'r': 24, 't': 56, 'b': 16},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", 'color': cores['texto_2'], 'size': 12},
        showlegend=False,
    )
    fig.update_xaxes(title='Volatilidade anualizada (%)', showgrid=True, gridcolor=cores['grade'], zeroline=False)
    fig.update_yaxes(title='CAGR (%)', showgrid=True, gridcolor=cores['grade'], zeroline=True,
                     zerolinecolor=cores['negativo'], zerolinewidth=1)
    return fig


# ---------------------------------------------------------------------------
# Interface Streamlit
# ---------------------------------------------------------------------------
SECOES = (
    'Fundamentalista',
    'Comparação setorial',
    'Mercado & risco',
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
    sinal = '+' if delta > 0 else ''
    return f'{sinal}{fmt(delta, tipo)}'


def render_cabecalho(
    ticker: str,
    setor: str,
    tipo: str,
    df: pd.DataFrame,
    arquivo: Path,
) -> None:
    ticker_b3 = normalizar_ticker_b3(ticker_b3_sugerido(ticker))
    periodicidade = tipo.capitalize()
    st.markdown(f'## {ticker}')
    st.markdown(
        f':blue-badge[{ticker_b3}] :gray-badge[{nome_setor(setor)}] :violet-badge[{periodicidade}]'
    )
    st.caption(
        f'{len(df)} períodos ({df["periodo"].iloc[0]} a {df["periodo"].iloc[-1]}) · '
        f'valores monetários em R$ bilhões · arquivo `{arquivo.name}`'
    )


def render_kpis(df: pd.DataFrame, disponiveis: list[str]) -> None:
    destaques = [
        c for c in ('p/l', 'p/vp', 'ev_ebitda', 'roe', 'roic', 'margem_liquida', 'dl_ebitda', 'payout')
        if c in disponiveis
    ]
    if not destaques:
        return
    periodo_atual = df['periodo'].iloc[-1]
    periodo_anterior = df['periodo'].iloc[-2] if len(df) > 1 else None
    st.subheader(f'Destaques · {periodo_atual}')
    for faixa in (destaques[:4], destaques[4:]):
        if not faixa:
            continue
        for coluna_st, nome in zip(st.columns(len(faixa)), faixa):
            m, serie = METRICAS[nome], escala(df, nome)
            atual = serie.iloc[-1]
            anterior = serie.iloc[-2] if len(serie) > 1 else None
            delta = None if anterior is None or pd.isna(anterior) or pd.isna(atual) else float(atual - anterior)
            serie_spark = serie.dropna().tolist()
            coluna_st.metric(
                label=m.label,
                value=fmt(atual, m.tipo),
                delta=None if delta is None else _formatar_delta(delta, m.tipo),
                delta_color=m.delta_color,
                delta_description=f'vs {periodo_anterior}' if delta is not None and periodo_anterior else None,
                help=m.ajuda or None,
                border=True,
                chart_data=serie_spark if len(serie_spark) >= 2 else None,
                chart_type='line',
            )


def render_aba_sobre(ticker: str, setor: str) -> None:
    ticker_b3 = normalizar_ticker_b3(ticker_b3_sugerido(ticker))
    with st.container(border=True):
        st.subheader(f'{ticker} ({ticker_b3})')
        st.write(
            SOBRE_EMPRESA.get(
                ticker.lower(),
                'Ainda não há texto para esta empresa. Inclua-o em `SOBRE_EMPRESA`, no início do app.',
            )
        )
    # Grafo de receita: <raiz>/<setor>/<ticker>/<ticker>_grafo_receita_<periodo>.html (o mais recente).
    pasta_grafo = Path(RAIZ_GRAFO_RECEITA) / setor / ticker.lower()
    grafos = sorted(pasta_grafo.glob(f'{ticker.lower()}_grafo_receita_*.html'), key=lambda p: p.stat().st_mtime)
    if grafos:
        st.subheader('Como a empresa gera receita')
        st.caption(f'Grafo interativo: passe o mouse ou clique nos nós para ver o detalhe · `{grafos[-1].name}`')
        try:
            html_grafo = grafos[-1].read_text(encoding='utf-8')
        except OSError:
            st.warning(f'Não foi possível ler o arquivo do grafo de receita (`{grafos[-1].name}`).')
        else:
            components.html(html_grafo, height=ALTURA_GRAFO_RECEITA, scrolling=True)


def render_aba_explorar(df: pd.DataFrame, disponiveis: list[str], cores: dict) -> None:
    if not disponiveis:
        st.info('Nenhum indicador disponível para exploração.')
        return

    unidades_disponiveis = list(dict.fromkeys(METRICAS[c].unidade for c in disponiveis))
    with st.container(border=True):
        col_unidade, col_forma, col_zero = st.columns([3, 1.5, 1.5])
        unidade_filtro = col_unidade.pills(
            'Filtrar por unidade',
            options=['Todas', *unidades_disponiveis],
            default='Todas',
            selection_mode='single',
            key='explorar_unidade_br',
        ) or 'Todas'
        forma = col_forma.segmented_control(
            'Tipo de gráfico',
            options=['Linha', 'Barra'],
            default='Linha',
            selection_mode='single',
            key='explorar_forma_br',
        ) or 'Linha'
        ref_zero = col_zero.toggle('Destacar linha zero', value=False, key='explorar_zero_br')

        opcoes_filtradas = (
            disponiveis if unidade_filtro == 'Todas'
            else [c for c in disponiveis if METRICAS[c].unidade == unidade_filtro]
        )
        escolhidos = st.multiselect(
            'Indicadores (combine somente indicadores da mesma unidade)',
            options=opcoes_filtradas,
            default=opcoes_filtradas[:1],
            format_func=lambda c: f'{METRICAS[c].label} ({METRICAS[c].unidade})',
            key=f'explorar_indicadores_br_{unidade_filtro}',
        )

    unidades = {METRICAS[c].unidade for c in escolhidos}
    if not escolhidos:
        st.info('Escolha ao menos um indicador.')
    elif len(unidades) > 1:
        st.warning(
            f'Unidades diferentes selecionadas ({", ".join(sorted(unidades))}). '
            'Use o filtro de unidade acima para combinar indicadores compatíveis.'
        )
    else:
        titulo = ' · '.join(METRICAS[c].label for c in escolhidos)
        fig = (linhas if forma == 'Linha' else barras)(df, escolhidos, titulo, cores)
        if ref_zero:
            fig.add_hline(y=0, line={'color': cores['negativo'], 'width': 1.5, 'dash': 'dot'})
        with st.container(border=True):
            exibir_grafico(fig, key='explorar_grafico_br')


def render_aba_dados(df: pd.DataFrame, disponiveis: list[str], arquivo: Path) -> None:
    tabela = pd.DataFrame({'Período': df['periodo']})
    for col in disponiveis:
        tabela[f'{METRICAS[col].label} ({METRICAS[col].unidade})'] = escala(df, col).round(2)

    col_busca, col_orient = st.columns([2, 1.5])
    busca = col_busca.text_input(
        'Filtrar indicador',
        placeholder='Ex.: Margem, ROE, Dívida, FCF...',
        key='dados_busca_br',
    ).strip().lower()
    orientacao = col_orient.segmented_control(
        'Orientação',
        options=['Indicadores nas linhas', 'Períodos nas linhas'],
        default='Indicadores nas linhas',
        selection_mode='single',
        key='dados_orientacao_br',
    ) or 'Indicadores nas linhas'

    if orientacao == 'Indicadores nas linhas':
        exibicao = tabela.set_index('Período').T
        if busca:
            exibicao = exibicao[exibicao.index.str.lower().str.contains(busca, regex=False)]
        st.dataframe(exibicao, width='stretch')
        csv_exibido = exibicao.to_csv(sep=';').encode('utf-8')
    else:
        colunas_visiveis = ['Período'] + [
            c for c in tabela.columns[1:] if not busca or busca in c.lower()
        ]
        exibicao = tabela[colunas_visiveis]
        st.dataframe(exibicao, width='stretch', hide_index=True)
        csv_exibido = exibicao.to_csv(sep=';', index=False).encode('utf-8')

    col_dl1, col_dl2, _ = st.columns([1.4, 1.4, 3])
    col_dl1.download_button(
        'Baixar tabela exibida (CSV)',
        csv_exibido,
        file_name=f'{arquivo.stem}_formatado.csv',
        mime='text/csv',
        width='stretch',
    )
    col_dl2.download_button(
        'Baixar dados brutos filtrados (CSV)',
        df.to_csv(sep=';', index=False).encode('utf-8'),
        file_name=arquivo.name,
        mime='text/csv',
        width='stretch',
    )


def render_fundamentalista(
    df: pd.DataFrame,
    disponiveis: list[str],
    ticker: str,
    setor: str,
    tipo: str,
    arquivo: Path,
    cores: dict,
) -> None:
    def existentes(*colunas: str) -> list[str]:
        return [c for c in colunas if c in disponiveis]

    render_cabecalho(ticker, setor, tipo, df, arquivo)
    render_kpis(df, disponiveis)
    st.divider()

    (
        aba_sobre,
        aba_multiplos,
        aba_rentabilidade,
        aba_endividamento,
        aba_caixa,
        aba_proventos,
        aba_explorar,
        aba_dados,
    ) = st.tabs(
        [
            'Sobre',
            'Múltiplos',
            'Rentabilidade',
            'Endividamento',
            'Fluxo de caixa',
            'Proventos',
            'Explorar',
            'Dados',
        ],
        key='tabs_fundamentalista_br',
        on_change='rerun',
    )

    with aba_sobre:
        if aba_sobre.open:
            render_aba_sobre(ticker, setor)

    with aba_multiplos:
        if aba_multiplos.open:
            bloco(
                df,
                cores,
                [
                    (linhas, existentes('p/l', 'p/vp', 'ev_ebitda'), 'Múltiplos de mercado'),
                    (linhas, existentes('l/p'), 'Earnings yield (L/P)'),
                    (barras, existentes('valor_mercado'), 'Valor de mercado'),
                    (linhas, existentes('lpa', 'lpa_acum', 'vpa'), 'LPA e VPA'),
                ],
                prefixo_chave='mult_br_',
            )

    with aba_rentabilidade:
        if aba_rentabilidade.open:
            bloco(
                df,
                cores,
                [
                    (linhas, existentes('roe', 'roic'), 'ROE e ROIC'),
                    (linhas, existentes('margem_liquida'), 'Margem líquida'),
                    (barras, existentes('ebitda', 'ebitda_acum'), 'EBITDA'),
                    (linhas, existentes('effective_tax_rate', 'reinvestment_rate'),
                     'Alíquota efetiva de IR e taxa de reinvestimento'),
                ],
                prefixo_chave='rent_br_',
            )

    with aba_endividamento:
        if aba_endividamento.open:
            bloco(
                df,
                cores,
                [
                    (barras, existentes('divida_bruta', 'caixa_total', 'divida_liquida'),
                     'Dívida bruta, caixa e dívida líquida'),
                    (linhas, existentes('dl_ebitda', 'dl_pl'), 'Alavancagem'),
                ],
                prefixo_chave='endiv_br_',
            )

    with aba_caixa:
        if aba_caixa.open:
            bloco(
                df,
                cores,
                [
                    (barras, existentes('fco', 'fci', 'fcf'), 'Fluxos de caixa (FCO, FCI, FCF)'),
                    (barras, existentes('fco_nao_acum', 'fci_nao_acum', 'fcf_nao_acum'),
                     'Fluxos de caixa no trimestre'),
                    (barras, existentes('fco_acum', 'fci_acum', 'fcf_acum'),
                     'Fluxos de caixa acumulados no ano'),
                    (barras, existentes('free_cash_flow'), 'Free cash flow'),
                    (barras, existentes('capex', 'capex_acum', 'net_capex', 'adjusted_net_capex'), 'Capex'),
                    (barras, existentes('fcfe', 'fcff'), 'FCFE e FCFF'),
                    (barras, existentes('working_capital', 'change_in_non_cash_wc'), 'Capital de giro'),
                ],
                prefixo_chave='caixa_br_',
            )

    with aba_proventos:
        if aba_proventos.open:
            bloco(
                df,
                cores,
                [
                    (barras, existentes('proventos', 'buyback', 'buyback_nao_acum'), 'Proventos e recompras'),
                    (linhas, existentes('payout'), 'Payout'),
                ],
                prefixo_chave='prov_br_',
            )

    with aba_explorar:
        if aba_explorar.open:
            render_aba_explorar(df, disponiveis, cores)

    with aba_dados:
        if aba_dados.open:
            render_aba_dados(df, disponiveis, arquivo)


def render_comparacao_setorial(
    catalogo: dict,
    tipo: str,
    ticker: str,
    cores: dict,
) -> None:
    st.markdown('## Comparação setorial de múltiplos')
    st.caption(
        f'Periodicidade: **{tipo.capitalize()}**. '
        f'**{ticker}** aparece destacada em azul nos gráficos.'
    )

    with st.container(border=True):
        col_setores, col_periodo = st.columns([3, 2])
        setores_sel = col_setores.multiselect(
            'Setores',
            sorted(catalogo),
            default=sorted(catalogo),
            format_func=nome_setor,
            key='comp_setores_br',
        )
        modo = col_periodo.segmented_control(
            'Período de comparação',
            options=['Último de cada empresa', 'Período específico'],
            default='Último de cada empresa',
            selection_mode='single',
            key='comp_modo_br',
        ) or 'Último de cada empresa'
        periodo_ranking = None
        if modo == 'Período específico':
            opcoes = periodos_do_catalogo(catalogo, tipo, setores_sel)
            if opcoes:
                periodo_ranking = col_periodo.selectbox('Período', opcoes, key='comp_periodo_especifico_br')

        categoria = st.pills(
            'Categoria de indicadores',
            options=list(CATEGORIAS_RANKING),
            default='Todos',
            selection_mode='single',
            key='comp_categoria_br',
        ) or 'Todos'

    dados = comparativo(catalogo, tipo, setores_sel, periodo_ranking)
    if dados.empty:
        st.info('Selecione ao menos um setor com empresas no período escolhido.')
        return

    if periodo_ranking is None and dados['Período'].nunique() > 1:
        st.warning(
            'As empresas têm últimos períodos diferentes '
            f'({", ".join(sorted(dados["Período"].unique()))}). '
            'Para comparar todas na mesma data, escolha **Período específico** acima.'
        )

    indicadores = CATEGORIAS_RANKING[categoria]
    for i in range(0, len(indicadores), 2):
        par = indicadores[i:i + 2]
        colunas_st = st.columns(2) if len(par) == 2 else [st.container()]
        for coluna, col_ind in zip(colunas_st, par):
            with coluna:
                with st.container(border=True):
                    exibir_grafico(ranking_barras(dados, col_ind, cores, ticker), key=f'rank_br_{col_ind}')

    st.subheader('Tabela comparativa')
    st.caption('Dívida líquida negativa (DL/EBITDA e DL/PL) significa caixa líquido. Clique no cabeçalho para ordenar.')
    st.dataframe(
        dados.round(2),
        width='stretch',
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(f'{METRICAS[c].label} ({METRICAS[c].unidade})', format='%.2f')
            for c in RANKING
        },
    )
    st.download_button(
        'Baixar tabela comparativa (CSV)',
        dados.round(2).to_csv(sep=';', index=False).encode('utf-8'),
        file_name=f'comparativo_b3_{tipo}.csv',
        mime='text/csv',
    )


def _alternar_tickers_mercado_b3(tickers_grupo: list[str]) -> None:
    """Adiciona os tickers do setor à seleção de Mercado & risco (ou remove se todos já estiverem)."""
    atuais = list(dict.fromkeys(
        str(t).strip().upper() for t in st.session_state.get('indicadores_gerais_acoes_b3', []) if str(t).strip()
    ))
    conjunto_atual = {normalizar_ticker_b3(t) for t in atuais}
    grupo_norm = {normalizar_ticker_b3(t) for t in tickers_grupo}
    if grupo_norm.issubset(conjunto_atual):
        st.session_state['indicadores_gerais_acoes_b3'] = [
            t for t in atuais if normalizar_ticker_b3(t) not in grupo_norm
        ]
    else:
        novos = [t for t in tickers_grupo if normalizar_ticker_b3(t) not in conjunto_atual]
        st.session_state['indicadores_gerais_acoes_b3'] = [*atuais, *novos]


def _definir_tickers_mercado_b3(tickers_novos: list[str]) -> None:
    st.session_state['indicadores_gerais_acoes_b3'] = list(dict.fromkeys(tickers_novos))


def render_mercado_risco(catalogo: dict, ticker_atual: str, cores: dict) -> None:
    st.markdown('## Mercado & risco')
    st.caption('Análise de preços ajustados, retornos, volatilidade, risco (vs Ibovespa) e correlação via Yahoo Finance.')

    acoes = {
        ticker_b3_sugerido(ticker_): nome_setor(setor_)
        for setor_, empresas in catalogo.items()
        for ticker_ in empresas
    }
    tickers_por_setor = {
        setor_: sorted(ticker_b3_sugerido(ticker_) for ticker_ in empresas)
        for setor_, empresas in sorted(catalogo.items())
    }
    periodos_mercado = {'2 anos': '2y', '5 anos': '5y', '10 anos': '10y'}

    ticker_default = ticker_b3_sugerido(ticker_atual)
    if 'indicadores_gerais_acoes_b3' not in st.session_state:
        st.session_state['indicadores_gerais_acoes_b3'] = [ticker_default]
    selecionados_estado = [
        str(t).strip().upper() for t in st.session_state['indicadores_gerais_acoes_b3'] if str(t).strip()
    ]
    opcoes_acoes = sorted(set(acoes) | set(selecionados_estado))

    with st.container(border=True):
        col_acoes, col_hist = st.columns([3, 1.5])
        tickers_brutos = col_acoes.multiselect(
            'Ações (selecione abaixo, clique em um setor ou digite tickers externos)',
            options=opcoes_acoes,
            format_func=lambda ticker_: (
                f'{normalizar_ticker_b3(ticker_)} — {acoes[ticker_]}'
                if ticker_ in acoes else f'{normalizar_ticker_b3(ticker_)} (ticker manual)'
            ),
            accept_new_options=True,
            placeholder='Selecione ou digite um ticker (ex.: PETR4)',
            key='indicadores_gerais_acoes_b3',
        )
        periodo_mercado = col_hist.segmented_control(
            'Histórico de preços',
            options=list(periodos_mercado),
            default='2 anos',
            selection_mode='single',
            key='indicadores_gerais_periodo_br',
        ) or '2 anos'

        st.caption('Adicionar empresas por setor:')
        conjunto_norm = {normalizar_ticker_b3(t) for t in tickers_brutos if str(t).strip()}
        with st.container(horizontal=True, gap='small'):
            for setor_chave, tickers_setor in tickers_por_setor.items():
                grupo_norm = {normalizar_ticker_b3(t) for t in tickers_setor}
                todos_no_setor = bool(grupo_norm) and grupo_norm.issubset(conjunto_norm)
                prefixo = '✓' if todos_no_setor else '+'
                st.button(
                    f'{prefixo} {nome_setor(setor_chave)} ({len(tickers_setor)})',
                    key=f'mercado_br_setor_{setor_chave}',
                    type='primary' if todos_no_setor else 'secondary',
                    on_click=_alternar_tickers_mercado_b3,
                    args=(tickers_setor,),
                    help=(
                        'Clique para remover os tickers deste setor'
                        if todos_no_setor
                        else f'Adicionar todos os {len(tickers_setor)} tickers de {nome_setor(setor_chave)}'
                    ),
                )
            todos_tickers = sorted(acoes)
            todos_norm = {normalizar_ticker_b3(t) for t in todos_tickers}
            todos_selecionados = bool(todos_norm) and todos_norm.issubset(conjunto_norm)
            st.button(
                f'Todos ({len(todos_tickers)})',
                key='mercado_br_setor_todos',
                type='primary' if todos_selecionados else 'secondary',
                on_click=_definir_tickers_mercado_b3,
                args=(todos_tickers,),
                help='Selecionar todas as empresas do catálogo',
            )
            st.button(
                'Limpar',
                key='mercado_br_setor_limpar',
                on_click=_definir_tickers_mercado_b3,
                args=([],),
                disabled=not conjunto_norm,
                help='Limpar a seleção atual',
            )

    tickers = list(dict.fromkeys(normalizar_ticker_b3(t) for t in tickers_brutos if str(t).strip()))
    if not tickers:
        st.info('Escolha ao menos uma ação.')
        return

    periodo_yf = periodos_mercado[periodo_mercado]
    with st.spinner('Baixando preços das ações selecionadas...'):
        precos_acoes = carregar_precos_fechamento(tuple(tickers), periodo_yf)
    if precos_acoes.empty:
        st.warning('Não foi possível obter os preços das ações selecionadas.')
        return

    aba_precos, aba_volatilidade, aba_risco = st.tabs(
        [
            'Preços & retornos',
            'Volatilidade & distribuição',
            'Risco, retorno & correlação',
        ],
        key='tabs_mercado_br',
        on_change='rerun',
    )

    with aba_precos:
        if aba_precos.open:
            with st.container(border=True):
                exibir_grafico(
                    linhas_mercado(precos_acoes, 'Preços ajustados das ações', 'R$', cores),
                    key='mercado_br_precos',
                )
            retorno_acumulado = precos_acoes.apply(
                lambda serie: serie / serie.dropna().iloc[0] - 1 if serie.notna().any() else serie
            ).dropna(how='all')
            grafico_retorno = linhas_mercado(retorno_acumulado, 'Retorno acumulado', '%', cores, formato='pct')
            grafico_retorno.add_hline(y=0, line={'color': cores['negativo'], 'width': 1.5, 'dash': 'dot'})
            with st.container(border=True):
                exibir_grafico(grafico_retorno, key='mercado_br_retorno')

            heatmap = heatmap_retornos_anuais(precos_acoes, cores)
            if heatmap is None:
                st.info('O histórico selecionado não contém anos suficientes para calcular os retornos anuais.')
            else:
                with st.container(border=True):
                    exibir_grafico(heatmap, key='mercado_br_heatmap_anual')

            momentum = (precos_acoes - precos_acoes.shift(252)).dropna(how='all')
            if momentum.empty:
                st.info('O histórico selecionado não contém 252 pregões para calcular o momentum de um ano.')
            else:
                grafico_momentum = linhas_mercado(momentum, 'Momentum — 1 ano (252 pregões)', 'R$', cores)
                grafico_momentum.add_hline(y=0, line={'color': cores['negativo'], 'width': 1.5, 'dash': 'dot'})
                with st.container(border=True):
                    exibir_grafico(grafico_momentum, key='mercado_br_momentum')

    with aba_volatilidade:
        if aba_volatilidade.open:
            retornos_log = np.log(precos_acoes / precos_acoes.shift(1))
            volatilidade = (retornos_log.rolling(252, min_periods=252).std() * np.sqrt(252)).dropna(how='all')
            volatilidade_movel = (retornos_log.rolling(60, min_periods=60).std() * np.sqrt(252)).dropna(how='all')

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                if volatilidade.empty:
                    st.info('O histórico selecionado não contém 252 pregões para calcular a volatilidade anualizada.')
                else:
                    with st.container(border=True):
                        exibir_grafico(
                            linhas_mercado(volatilidade, 'Volatilidade anualizada (252 pregões)', '%', cores, formato='pct'),
                            key='mercado_br_vol_252',
                        )
            with col_v2:
                if volatilidade_movel.empty:
                    st.info('O histórico selecionado não contém 60 pregões para calcular a volatilidade móvel.')
                else:
                    with st.container(border=True):
                        exibir_grafico(
                            linhas_mercado(volatilidade_movel, 'Volatilidade móvel (60 pregões)', '%', cores, formato='pct'),
                            key='mercado_br_vol_60',
                        )

            if len(precos_acoes.columns) > MAX_ATIVOS_HISTOGRAMA:
                st.info(
                    f'Os histogramas individuais suportam até {MAX_ATIVOS_HISTOGRAMA} ações simultâneas '
                    f'({len(precos_acoes.columns)} selecionadas).'
                )
            else:
                grafico_retornos = grafico_retornos_logaritmicos(precos_acoes, cores)
                if grafico_retornos is not None:
                    with st.container(border=True):
                        exibir_grafico(grafico_retornos, key='mercado_br_retornos_log')

    with aba_risco:
        if aba_risco.open:
            st.caption('Beta contra o Ibovespa; CAGR do período selecionado; VaR e CVaR diários a 95% de confiança.')
            with st.spinner('Calculando os indicadores de risco e retorno...'):
                precos_mercado = carregar_precos_fechamento(('^BVSP',), periodo_yf)
            if precos_mercado.empty or '^BVSP' not in precos_mercado or precos_mercado['^BVSP'].dropna().empty:
                st.warning('Não foi possível obter os preços do Ibovespa para calcular o beta.')
            else:
                tabela_risco = tabela_risco_retorno(precos_acoes, precos_mercado['^BVSP'])
                st.dataframe(
                    tabela_risco,
                    width='stretch',
                    hide_index=True,
                    column_config={
                        'Beta': st.column_config.NumberColumn('Beta', format='%.2f'),
                        'Hurst': st.column_config.NumberColumn('Hurst', format='%.3f'),
                        'CAGR': st.column_config.NumberColumn('CAGR', format='%.2f%%'),
                        'Maior drawdown': st.column_config.NumberColumn('Maior drawdown', format='%.2f%%'),
                        'VaR': st.column_config.NumberColumn('VaR', format='%.2f%%'),
                        'CVaR': st.column_config.NumberColumn('CVaR', format='%.2f%%'),
                        'VaR (student-t)': st.column_config.NumberColumn('VaR (student-t)', format='%.2f%%'),
                        'CVaR (student-t)': st.column_config.NumberColumn('CVaR (student-t)', format='%.2f%%'),
                    },
                )
                st.caption(
                    'Hurst: abaixo de 0,5 indica reversão à média; perto de 0,5, comportamento aleatório; '
                    'acima de 0,5, persistência de tendência.'
                )
                col_r1, col_r2 = st.columns(2)
                with col_r1:
                    with st.container(border=True):
                        exibir_grafico(
                            grafico_risco_retorno(precos_acoes, tabela_risco, cores),
                            key='mercado_br_risco_retorno',
                        )
                with col_r2:
                    heatmap_correlacoes = heatmap_correlacao(precos_acoes, cores)
                    if heatmap_correlacoes is not None:
                        with st.container(border=True):
                            exibir_grafico(heatmap_correlacoes, key='mercado_br_correlacao')


def main() -> None:
    st.set_page_config(page_title='Indicadores fundamentalistas — Brasil', page_icon='📊', layout='wide')
    aplicar_estilo()
    cores = PALETA['dark']

    st.sidebar.markdown('### 📊 Indicadores Brasil')
    secao = st.sidebar.radio('Navegação', SECOES, key='secao_ativa_br')
    st.sidebar.divider()

    with st.sidebar.expander('Configurações e dados', expanded=False):
        raiz = st.text_input('Diretório dos indicadores', value=RAIZ_PADRAO)
        if st.button('Recarregar dados e preços', width='stretch'):
            st.cache_data.clear()
            st.rerun()

    if not Path(raiz).is_dir():
        st.error(f'Diretório não encontrado: `{raiz}`')
        st.stop()

    catalogo = mapear(raiz)
    if not catalogo:
        st.error(
            f'Nenhum arquivo no padrão `<setor>/<ticker>/<ticker>_indicadores_<tipo>.csv` em `{raiz}`.'
        )
        st.stop()

    st.sidebar.subheader('Empresa')
    setor = st.sidebar.selectbox(
        'Setor',
        sorted(catalogo),
        format_func=lambda s: f'{nome_setor(s)} ({len(catalogo[s])})',
    )
    ticker = st.sidebar.selectbox(
        'Empresa',
        sorted(catalogo[setor]),
        format_func=lambda t: f'{t} ({normalizar_ticker_b3(ticker_b3_sugerido(t))})',
    )
    tipos = catalogo[setor][ticker]
    opcoes_tipo = sorted(tipos)
    if len(opcoes_tipo) >= 2:
        tipo = st.sidebar.segmented_control(
            'Periodicidade',
            options=opcoes_tipo,
            default=opcoes_tipo[0],
            selection_mode='single',
            format_func=str.capitalize,
        ) or opcoes_tipo[0]
    else:
        tipo = opcoes_tipo[0]
        st.sidebar.caption(f'Periodicidade disponível: **{tipo.capitalize()}**')

    arquivo = Path(tipos[tipo])
    try:
        df = carregar(str(arquivo), _mtime_seguro(arquivo))
    except (OSError, ValueError, pd.errors.EmptyDataError):
        st.error(f'Não foi possível ler os dados de `{arquivo.name}`.')
        st.stop()

    if df.empty:
        st.warning(f'O arquivo `{arquivo.name}` não contém períodos válidos.')
        st.stop()

    disponiveis = [c for c in METRICAS if c in df.columns]
    periodos = df['periodo'].tolist()

    if secao == 'Fundamentalista':
        st.sidebar.subheader('Período')
        if len(periodos) >= 2:
            inicio, fim = st.sidebar.select_slider(
                'Intervalo',
                options=periodos,
                value=(periodos[0], periodos[-1]),
                label_visibility='collapsed',
            )
            idx_inicio, idx_fim = periodos.index(inicio), periodos.index(fim)
            df = df.iloc[idx_inicio:idx_fim + 1].reset_index(drop=True)
        else:
            st.sidebar.caption(f'Período único disponível: **{periodos[0]}**')

        render_fundamentalista(
            df=df,
            disponiveis=disponiveis,
            ticker=ticker,
            setor=setor,
            tipo=tipo,
            arquivo=arquivo,
            cores=cores,
        )
    elif secao == 'Comparação setorial':
        render_comparacao_setorial(
            catalogo=catalogo,
            tipo=tipo,
            ticker=ticker,
            cores=cores,
        )
    else:
        render_mercado_risco(
            catalogo=catalogo,
            ticker_atual=ticker,
            cores=cores,
        )


if __name__ == '__main__':
    main()
