# ============================================
# PROJETO: DETECÇÃO DE FRAUDES BANCÁRIAS
# ============================================

# Importação das bibliotecas
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

# ============================================
# CARREGAMENTO DO DATASET
# ============================================

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

df = pd.read_csv(url)

# ============================================
# VISUALIZAÇÃO INICIAL
# ============================================

print("\nPrimeiras linhas do dataset:\n")
print(df.head())

print("\nInformações do dataset:\n")
print(df.info())

print("\nEstatísticas gerais:\n")
print(df.describe())

# ============================================
# DISTRIBUIÇÃO DAS CLASSES
# ============================================

print("\nQuantidade de transações normais e fraudulentas:\n")
print(df['Class'].value_counts())

# ============================================
# GRÁFICO DE DISTRIBUIÇÃO
# ============================================

sns.countplot(x='Class', data=df)

plt.title('Distribuição de Transações')
plt.xlabel('Classe')
plt.ylabel('Quantidade')

plt.show()

# ============================================
# SEPARAÇÃO DAS VARIÁVEIS
# ============================================

X = df.drop('Class', axis=1)

# ============================================
# MODELO DE DETECÇÃO DE ANOMALIAS
# ============================================

modelo = IsolationForest(
    contamination=0.002,
    random_state=42
)

modelo.fit(X)

# ============================================
# PREVISÕES
# ============================================

df['anomalia'] = modelo.predict(X)

print("\nResultado da detecção de anomalias:\n")
print(df['anomalia'].value_counts())

# ============================================
# FINALIZAÇÃO
# ============================================

print("\nProjeto finalizado com sucesso!")
print("O modelo identificou possíveis transações suspeitas.")
