# -*- coding: utf-8 -*-
"""Análisis estadístico de secularización en 11 países (respuesta 4 en adelante)
   Autor: Gustavo Izurieta Coto (investigador independiente)
   Basado en el informe "El péndulo de la confesionalidad"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración de gráficos
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# ============================================
# 1. Carga de datos (tablas del informe)
# ============================================

# Tabla 1: Ritmo de caída de identificación católica
df_ritmo = pd.DataFrame({
    'País': ['Colombia', 'Polonia', 'Argentina', 'España', 'Irlanda', 
             'Italia', 'México', 'Costa Rica', 'Portugal', 'Filipinas'],
    'Periodo': ['2013-2024', '2011-2021', '2013-2024', '2000-2022', '2002-2022',
                '2001-2022', '2000-2020', '2000-2025', '2000-2021', '2010-2020'],
    'Caída_total_pp': [-19.0, -16.6, -13.0, -20.5, -19.0,
                       -17.6, -10.2, -20.0, -5.3, -1.8],
    'Años': [11, 10, 11, 22, 20, 21, 20, 25, 21, 10],
    'Ritmo_pp_anio': [-1.73, -1.66, -1.18, -0.93, -0.95,
                      -0.84, -0.51, -0.80, -0.25, -0.18]
})

# Tabla 4: Año de primera ley laica vs ritmo de caída (para regresión)
df_regresion = pd.DataFrame({
    'País': ['Francia', 'México', 'Portugal', 'España', 'Argentina', 
             'Colombia', 'Irlanda', 'Polonia', 'Filipinas'],
    'Anio_primera_ley_laica': [1905, 1917, 1911, 1978, 1994, 1991, 2015, 1997, 1987],
    'Ritmo_caída_pp_anio': [-1.04, -0.51, -0.25, -0.93, -1.18, -1.73, -0.95, -1.66, -0.18]
})

# Tabla 3: Series de tiempo (identificación católica %)
df_tiempo = pd.DataFrame({
    'País': ['España', 'Francia', 'Irlanda', 'Polonia', 'México', 'Argentina', 'Colombia', 'Costa Rica'],
    1990: [85.0, 75.0, 92.0, 94.0, 90.0, 87.0, 85.0, 80.0],
    2000: [80.0, 70.0, 88.0, 91.0, 87.9, 79.0, 82.0, 72.0],
    2010: [72.0, 60.0, 84.0, 88.0, 84.0, 76.0, 79.0, 68.0],
    2015: [68.0, 55.0, 78.0, 84.0, 81.0, 72.0, 74.0, 64.0],
    2020: [62.0, 48.0, 72.0, 74.0, 77.7, 65.0, 66.0, 56.0],
    2025: [59.5, 46.0, 69.0, 71.0, 76.0, 58.0, 60.0, 52.0]
})

# Tabla para aceleración (caída anual por décadas)
df_aceleracion = pd.DataFrame({
    'País': ['España', 'Francia', 'Irlanda', 'Polonia', 'México'],
    '1990-2000': [-0.50, -0.50, -0.40, -0.30, -0.21],
    '2000-2010': [-0.80, -1.00, -0.60, -0.40, -0.30],
    '2010-2020': [-1.00, -1.20, -1.20, -1.40, -0.33]
})

# ============================================
# 2. Gráficos
# ============================================

# 2.1 Gráfico de barras: ritmo de caída por país
def plot_barras_ritmo():
    plt.figure()
    colores = ['darkred' if x < -1 else 'coral' for x in df_ritmo['Ritmo_pp_anio']]
    sns.barplot(data=df_ritmo, x='País', y='Ritmo_pp_anio', palette=colores)
    plt.title('Ritmo anual de caída de identificación católica (pp/año)')
    plt.ylabel('Puntos porcentuales por año')
    plt.xticks(rotation=45)
    plt.axhline(y=-0.5, color='gray', linestyle='--', linewidth=0.8)
    plt.tight_layout()
    plt.show()

# 2.2 Histograma de ritmos
def plot_histograma():
    plt.figure()
    plt.hist(df_ritmo['Ritmo_pp_anio'], bins=[-2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0],
             edgecolor='black', color='steelblue')
    plt.title('Histograma de ritmos de caída (pp/año)')
    plt.xlabel('Ritmo (pp/año)')
    plt.ylabel('Frecuencia (número de países)')
    plt.grid(axis='y', alpha=0.75)
    plt.show()

# 2.3 Diagrama de dispersión con regresión lineal (año laicidad vs ritmo)
def plot_regresion_lineal():
    x = df_regresion['Anio_primera_ley_laica']
    y = df_regresion['Ritmo_caída_pp_anio']
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    plt.figure()
    sns.scatterplot(x=x, y=y, s=100, color='darkgreen')
    plt.plot(x, intercept + slope * x, color='red', label=f'Regresión lineal (R²={r_value**2:.2f})')
    plt.title('Regresión lineal: año de primera ley laica vs ritmo de caída')
    plt.xlabel('Año de primera ley laica')
    plt.ylabel('Ritmo de caída (pp/año)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    print(f"Ecuación: Ritmo = {intercept:.2f} + {slope:.4f} * Año")
    print(f"R² = {r_value**2:.3f}, p-valor = {p_value:.4f}")

# 2.4 Series de tiempo (líneas) para varios países
def plot_series_tiempo():
    # Reestructurar datos para seaborn
    df_tiempo_melt = df_tiempo.melt(id_vars=['País'], var_name='Año', value_name='Porcentaje')
    df_tiempo_melt['Año'] = df_tiempo_melt['Año'].astype(int)
    
    plt.figure()
    sns.lineplot(data=df_tiempo_melt, x='Año', y='Porcentaje', hue='País', marker='o')
    plt.title('Evolución de la identificación católica (%)')
    plt.ylabel('% católicos')
    plt.ylim(40, 100)
    plt.grid(alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# 2.5 Aceleración de la secularización (gráfico de líneas comparado)
def plot_aceleracion():
    df_acel_melt = df_aceleracion.melt(id_vars=['País'], var_name='Década', value_name='Caída_anual_pp')
    plt.figure()
    sns.lineplot(data=df_acel_melt, x='Década', y='Caída_anual_pp', hue='País', marker='o')
    plt.title('Aceleración de la secularización: caída anual por década')
    plt.ylabel('Caída anual (pp/año)')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()

# 2.6 Mapa de calor de correlaciones (con matriz calculada)
def plot_correlaciones():
    # Preparar datos: combinamos tabla de ritmo y año laicidad (solo países con ambos)
    df_corr = pd.merge(
        df_ritmo[['País', 'Ritmo_pp_anio', 'Caída_total_pp']],
        df_regresion[['País', 'Anio_primera_ley_laica']],
        on='País', how='inner'
    )
    # Añadir % sin religión (aproximado de tabla 2)
    sin_religion = {
        'España': 40, 'Francia': 51, 'Irlanda': 14.4, 'Polonia': 6.5,
        'México': 2.46, 'Argentina': 20, 'Colombia': 25, 'Costa Rica': 15,
        'Portugal': 14.5, 'Filipinas': 5.0, 'Italia': 37
    }
    df_corr['Sin_religion_2025'] = df_corr['País'].map(sin_religion)
    # Calcular correlaciones
    corr_matrix = df_corr[['Anio_primera_ley_laica', 'Ritmo_pp_anio', 'Caída_total_pp', 'Sin_religion_2025']].corr()
    
    plt.figure()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, vmin=-1, vmax=1)
    plt.title('Matriz de correlación (Pearson)')
    plt.show()
    
    print("\nMatriz de correlación numérica:")
    print(corr_matrix.round(3))

# 2.7 Regresión lineal para un país específico (España)
def plot_regresion_espana():
    años = [1990, 2000, 2010, 2015, 2020, 2025]
    catolicos = [85.0, 80.0, 72.0, 68.0, 62.0, 59.5]
    slope, intercept, r_value, p_value, std_err = stats.linregress(años, catolicos)
    
    plt.figure()
    sns.scatterplot(x=años, y=catolicos, s=100, color='blue')
    plt.plot(años, intercept + slope * np.array(años), color='red', 
             label=f'Tendencia: caída {slope:.2f} pp/año, R²={r_value**2:.3f}')
    plt.title('Regresión lineal: caída del catolicismo en España (1990-2025)')
    plt.xlabel('Año')
    plt.ylabel('% católicos')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    # Proyección para 2035
    year2035 = 2035
    pred2035 = intercept + slope * year2035
    print(f"Proyección para 2035: {pred2035:.1f}% católicos")
    print(f"Ecuación: %Católicos = {intercept:.1f} + {slope:.2f} * Año")

# ============================================
# 3. Ejecutar todos los gráficos
# ============================================
# ============================================
# EXPORTACIÓN A CSV Y EXCEL
# ============================================

# Crear un escritor de Excel con múltiples hojas
with pd.ExcelWriter('datos_brutos_informe.xlsx', engine='openpyxl') as writer:
    df_ritmo.to_excel(writer, sheet_name='Ritmo_caida', index=False)
    df_regresion.to_excel(writer, sheet_name='Regresion_anio_laico', index=False)
    df_tiempo.to_excel(writer, sheet_name='Series_tiempo_1990_2025', index=False)
    df_aceleracion.to_excel(writer, sheet_name='Aceleracion_por_decada', index=False)
    # Si quieres también guardar la matriz de correlación calculada
    # (se genera dentro de plot_correlaciones, pero podemos calcularla aquí)
    df_corr_temp = pd.merge(
        df_ritmo[['País', 'Ritmo_pp_anio', 'Caída_total_pp']],
        df_regresion[['País', 'Anio_primera_ley_laica']],
        on='País', how='inner'
    )
    sin_religion = {
        'España': 40, 'Francia': 51, 'Irlanda': 14.4, 'Polonia': 6.5,
        'México': 2.46, 'Argentina': 20, 'Colombia': 25, 'Costa Rica': 15,
        'Portugal': 14.5, 'Filipinas': 5.0, 'Italia': 37
    }
    df_corr_temp['Sin_religion_2025'] = df_corr_temp['País'].map(sin_religion)
    df_corr_temp.to_excel(writer, sheet_name='Base_correlaciones', index=False)

# También guardar cada DataFrame como CSV individual
df_ritmo.to_csv('ritmo_caida.csv', index=False, encoding='utf-8-sig')
df_regresion.to_csv('regresion_anio_laico.csv', index=False, encoding='utf-8-sig')
df_tiempo.to_csv('series_tiempo.csv', index=False, encoding='utf-8-sig')
df_aceleracion.to_csv('aceleracion.csv', index=False, encoding='utf-8-sig')
df_corr_temp.to_csv('base_correlaciones.csv', index=False, encoding='utf-8-sig')

print("✅ Datos exportados: datos_brutos_informe.xlsx y 5 archivos CSV")

if __name__ == "__main__":
    print("=== ANÁLISIS ESTADÍSTICO DE SECULARIZACIÓN (RESPUESTA 4 EN ADELANTE) ===\n")
    plot_barras_ritmo()
    plot_histograma()
    plot_regresion_lineal()
    plot_series_tiempo()
    plot_aceleracion()
    plot_correlaciones()
    plot_regresion_espana()
    print("\nAnálisis completado. Los gráficos se han mostrado arriba.")
    
