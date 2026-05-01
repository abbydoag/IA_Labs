import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from collections import Counter
from wordcloud import WordCloud

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

#Label = ham o spam
#text = mensaje

df = pd.read_csv('spam_ham.csv', encoding='latin-1', on_bad_lines='skip', sep=';')
df['Label'] = df['Label'].str.replace('ham"""', 'ham')

"""
PARTE 2
exploracion incial 
"""

def initial_visualizations():
    random_messages = df.sample(n=5)
    print("- 5 mensajes aleatorios:")
    print(random_messages)
    print("\n- Total de mensajes: " + str(len(df))+"\n")
    
    #distribucion
    spam_ham_dist = df['Label'].value_counts()
    #proporcion
    spam_ham_prop = df['Label'].value_counts(normalize=True) * 100

    dist_prop_table = pd.DataFrame({
        'Label': spam_ham_dist.index,
        'Cantidad': spam_ham_dist.values,
        'Proporcion (%)': spam_ham_prop.values.round(2)
    })

    print("°° Distribucion y proporcion de mensajes °°")
    print(dist_prop_table)

#long. mensajes
df['length'] = df['SMS_TEXT'].str.len()

#separar
spam_lengths = df[df['Label'] == 'spam']['length'].dropna()
ham_lengths = df[df['Label'] == 'ham']['length'].dropna()

def densidades():
    #rango valores para densidad
    max_lenght = max(df['length'].max(), 200)
    x_range = np.linspace(0, max_lenght, 200)
    #kde = densidad
    if len(spam_lengths)>1 and len(ham_lengths)>1:
        spam_density = stats.gaussian_kde(spam_lengths)(x_range)
        ham_density =  stats.gaussian_kde(ham_lengths)(x_range)
        #estadisticas
        print("\n°° Estadísticas de longitud de mensajes °°")
        print(f"{'Metrica':<20} {'SPAM':<15} {'HAM':<15}")
        print("~"*50)
        print(f"{'Media':<20} {spam_lengths.mean():<15.1f} {ham_lengths.mean():<15.1f}")
        print(f"{'Mediana':<20} {spam_lengths.median():<15.1f} {ham_lengths.median():<15.1f}")
        print(f"{'Desviacion est.':<20} {spam_lengths.std():<15.1f} {ham_lengths.std():<15.1f}")
        print(f"{'Minimo':<20} {spam_lengths.min():<15} {ham_lengths.min():<15}")
        print(f"{'Máximo':<20} {spam_lengths.max():<15} {ham_lengths.max():<15}")

        #graficas
        fig, ax = plt.subplots(figsize=(12,6))
        ax.plot(x_range, spam_density, linewidth=2, label='SPAM', color='red')
        ax.plot(x_range, ham_density, linewidth=2, label='HAM', color='blue')
        ax.fill_between(x_range, spam_density, alpha=0.3, color='red')
        ax.fill_between(x_range, ham_density, alpha=0.3, color='blue')
        ax.axvline(spam_lengths.mean(), color='purple', linestyle='--', alpha=0.7, label=f'Media SPAM: {spam_lengths.mean():.0f}')
        ax.axvline(ham_lengths.mean(), color='green', linestyle='--', alpha=0.7, label=f'Media HAM: {ham_lengths.mean():.0f}')

        ax.set_title('Densidad Longitud de Mensajes SPAM vs HAM', fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitud mensajes (caracteres)', fontsize=12)
        ax.set_ylabel('Densidad', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

def frequent_words(df, top_n=20):

    #dicc de resultados
    results = {}

    for label in ['spam', 'ham']:
        #filtro
        messages = df[df['Label'] == label]['SMS_TEXT'].dropna()
        #todas las palabras
        message_words = []

        for message in messages:
            if isinstance(message, str):
                words = re.findall(r'\b[a-z0-9]+\b', message.lower())
            message_words.extend(words)

        #frecuencia palabra
        counter = Counter(message_words)
        common_words = counter.most_common(top_n) #las  mas comunes
        total = len(message_words)

        results[label] = {
            'palabras': common_words,
            'total': total,
            'contador': counter
        }

    print("\n°° Top 20 palabras frecuentes en spam y ham °°")
    print("\n- SPAM:")
    print(f"{'#':<4} {'Palabra':<20} {'Frecuencia':<12}")
    for i, (word, freq) in enumerate(results['spam']['palabras'], 1):
        print(f"{i:<4} {word:<20} {freq:<12}")
    
    print("\n- HAM:")
    print(f"{'#':<4} {'Palabra':<20} {'Frecuencia':<12}")
    for i, (word, freq) in enumerate(results['ham']['palabras'], 1):
        print(f"{i:<4} {word:<20} {freq:<12}")

    #diccionearios de spam y ham
    spam_dict = dict(results['spam']['palabras'])
    ham_dict = dict(results['ham']['palabras'])
    
    spam_set = set(spam_dict.keys())
    ham_set = set(ham_dict.keys())
    
    solo_spam = spam_set - ham_set
    solo_ham = ham_set - spam_set

    print("\n°° Palabras que solo salen en una categoría °°")
    
    if solo_spam:
        print(f"Solo en SPAM:")
        print(f"   {', '.join(sorted(solo_spam))}")
    if solo_ham:
        print(f"\nSolo en HAM:")
        print(f"   {', '.join(sorted(solo_ham))}")
    #graficas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7))
    #spam
    words_spam = [p[0] for p in results['spam']['palabras'][:20]]
    frecuencias_spam = [p[1] for p in results['spam']['palabras'][:20]]
    ax1.barh(words_spam, frecuencias_spam, color='darkred', alpha=0.8)
    ax1.set_title("TOP 20 PALABRAS EN SPAM", fontsize=14, fontweight='bold')
    ax1.set_xlabel('Frecuencia', fontsize=11)
    ax1.invert_yaxis()
    #ham
    words_ham = [p[0] for p in results['ham']['palabras'][:20]]
    frecuencias_ham = [p[1] for p in results['ham']['palabras'][:20]]
    ax2.barh(words_ham, frecuencias_ham, color='darkgreen', alpha=0.8)
    ax2.set_title("TOP 20 PALABRAS EN HAM", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Frecuencia", fontsize=11)
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.show()

def word_cloud(df):
    print("\n°° Visualizacion de palabras clave de SPAM y HAM °°")
    def prep_texto(text):
        if isinstance(text, str):
            text = text.lower()
            text = re.sub(r'[^a-z0-9\s]', '', text)
            return text
        return ""
    spam_text = " ".join([prep_texto(msg) for msg in df[df['Label'] == 'spam']['SMS_TEXT'].dropna()])
    ham_text = " ".join([prep_texto(msg) for msg in df[df['Label'] == 'ham']['SMS_TEXT'].dropna()])

    config_base_cloud = {
        'width': 800,
        'height': 400,
        'background_color': 'white',
        'max_words': 100,
        'random_state': 42
    }

    #graficas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))   
    
    print("\n-- WordCloud SPAM --")
    config_spam = config_base_cloud.copy()
    config_spam['colormap'] = 'hot'
    wordcloud_spam = WordCloud(**config_spam).generate(spam_text)
    ax1.imshow(wordcloud_spam, interpolation='bilinear')
    ax1.set_title("SPAM - Palabras mas frecuentes", fontsize=14, fontweight='bold', color='darkred')
    ax1.axis('off')
    print(f"- Palabras procesadas: {len(spam_text.split())}")
    print(f"- Palabras únicas: {len(set(spam_text.split()))}")

    print("\n-- WordCloud HAM --")
    config_ham = config_base_cloud.copy()
    config_ham['colormap'] = 'winter'
    wordcloud_ham = WordCloud(**config_ham).generate(ham_text)
    ax2.imshow(wordcloud_ham, interpolation='bilinear')
    ax2.set_title("HAM - Palabras mas frecuentes", fontsize=14, fontweight='bold', color='darkgreen')
    ax2.axis('off')
    print(f"- Palabras procesadas: {len(ham_text.split())}")
    print(f"- Palabras únicas: {len(set(ham_text.split()))}")

    plt.tight_layout()
    plt.show()

    return wordcloud_spam, wordcloud_ham

"""
PARTE 3
1. tokenizacion: texto en pedazos
2. conv a minusculas
3. elim. signos de puntuacion
4. elim. stopwords: remover palabras comunes
5. stemming O lemmatizacion (stemming: raiz de la palabra, es bastate bueno para este tipo de problemas (clasificacion))
"""

def transformacionesnltk(df):
    processed_texts = []

    for idx, row in df.iterrows():
        text = row['SMS_TEXT']
        if not isinstance(text, str):
            processed_texts.append("")
            continue

        #tokenizacion (en cvs esta en ingles)
        tokens = word_tokenize(text, language='english')
        
        #minusculas
        tokens = [token.lower() for token in tokens]
        
        #signos de puntuacion
        tokens = [token for token in tokens if token.isalpha()]
        
        #stopwords
        stopWords = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stopWords]
        
        #stemming
        stemming = SnowballStemmer('english')
        tokens = [stemming.stem(token) for token in tokens]

        processed_texts.append(" ".join(tokens))
        #fragmentos proceso
        if (idx+1) % 1000 == 0:
            print(f" --Procesados {idx + 1}/{len(df)} mensajes...")
        
    nltk_df = df.copy()
    nltk_df['texto procesado'] = processed_texts

    print(f"Preprocesamiento de texto finalizado: {len(nltk_df)} mensajes procesados")
    return nltk_df

def transformacion_fragmento(df):
    print("°° Ejemplo de transformaciones °°")
    ejemplo = df[df['Label'] == 'spam']['SMS_TEXT'].iloc[0]
    print(f"Ejemplo texto original:\n{ejemplo}")
    print(" Transformaciones:")
    #tokens
    tokens = word_tokenize(ejemplo, language='english')
    print(f" -- Tokenizacion: {tokens[:15]}" if len(tokens) > 15 else  f" -- Tokenizacion: {tokens}")
    #minusculos
    minusculas = [t.lower() for t in tokens]
    print(f" -- Minusculas: {tokens[:15]}" if len(minusculas) > 15 else  f" -- Minusculas: {minusculas}")
    #eliminar puntuciuon y stop words
    no_puntuacion = [t for t in minusculas if t.isalpha()]
    stop_words = set(stopwords.words('english'))
    no_stop_words = [t for t in no_puntuacion if t not in stop_words]

    print(f" -- Sin puntuacion: {no_puntuacion[:15]}" if len(no_puntuacion) > 15 else f" -- Sin puntuacion: {no_puntuacion}")
    print(f" -- Sin stop words: {no_stop_words[:15]}" if len(no_stop_words) > 15 else f" -- Sin stop words: {no_stop_words}")

    #stemming
    stemming = SnowballStemmer('english')
    stemmed = [stemming.stem(t) for t in no_stop_words]
    print(f" -- Stemming: {stemmed[:15]}" if len(stemmed)>15 else f" --  Stemming: {stemmed}")

    print(f"°° Resumen transformaciones °°")
    print(f"   Palabras originales: {len(tokens)}")
    print(f"   Palabras después de limpieza: {len(stemmed)}")
    print(f"   Reducción: {((len(tokens)-len(stemmed))/len(tokens)*100):.1f}%")


def analisis_post_preprocesamiento(nltk_df):
    #no. mensajes
    print("\n -- Numero de mensajes: "+str(len(nltk_df)))
    #proporciones
    print("\n°° Distribucion y proporcion de mensajes °°")
    spam_ham_dist_post = nltk_df['Label'].value_counts()
    spam_ham_prop_post = nltk_df['Label'].value_counts(normalize=True)*100

    dist_prop_table_post = pd.DataFrame({
        'Label': spam_ham_dist_post.index,
        'Cantidad': spam_ham_dist_post.values,
        'Proporcion (%)': spam_ham_prop_post.values.round(2)
    })
    print(dist_prop_table_post)
    
    #densidad de longitud
    #long. mensajes
    nltk_df['lenght'] = nltk_df['texto procesado'].str.split().str.len()
    #separar
    spam_lengths_post = nltk_df[nltk_df['Label'] == 'spam']['lenght'].dropna()
    ham_lengths_post = nltk_df[nltk_df['Label'] == 'ham']['lenght'].dropna()

    max_lenght_post = max(nltk_df['lenght'].max(), 200)
    x_range_post = np.linspace(0, max_lenght_post, 200)
    #kde
    if len(spam_lengths_post)>1 and len(ham_lengths_post)>1:
        spam_density_post = stats.gaussian_kde(spam_lengths_post)(x_range_post)
        ham_density_post =  stats.gaussian_kde(ham_lengths_post)(x_range_post)
        #estadisticas
        print("\n°° Estadísticas de longitud de mensajes °°")
        print(f"{'Metrica':<20} {'SPAM':<15} {'HAM':<15}")
        print("~"*50)
        print(f"{'Media':<20} {spam_lengths_post.mean():<15.1f} {ham_lengths_post.mean():<15.1f}")
        print(f"{'Mediana':<20} {spam_lengths_post.median():<15.1f} {ham_lengths_post.median():<15.1f}")
        print(f"{'Desviacion est.':<20} {spam_lengths_post.std():<15.1f} {ham_lengths_post.std():<15.1f}")
        print(f"{'Minimo':<20} {spam_lengths_post.min():<15} {ham_lengths_post.min():<15}")
        print(f"{'Máximo':<20} {spam_lengths_post.max():<15} {ham_lengths_post.max():<15}")

    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(x_range_post, spam_density_post, linewidth=2, label='SPAM', color='red')
    ax.plot(x_range_post, ham_density_post, linewidth=2, label='HAM', color='blue')
    ax.fill_between(x_range_post, spam_density_post, alpha=0.3, color='red')
    ax.fill_between(x_range_post, ham_density_post, alpha=0.3, color='blue')
    ax.axvline(spam_lengths.mean(), color='purple', linestyle='--', alpha=0.7, label=f'Media SPAM: {spam_lengths_post.mean():.0f}')
    ax.axvline(ham_lengths.mean(), color='green', linestyle='--', alpha=0.7, label=f'Media HAM: {ham_lengths_post.mean():.0f}')
    
    ax.set_title('Densidad Longitud de Mensajes SPAM vs HAM (POST NLTK)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Longitud mensajes (no. palabras)', fontsize=12)
    ax.set_ylabel('Densidad', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    #20 palabras mas frecuentes
    results_post = {}
    for label in ['spam', 'ham']:
        #filtro
        messages = nltk_df[nltk_df['Label'] == label]['texto procesado'].dropna()
        #todas las palabras
        message_words = []

        for message in messages:
            if isinstance(message, str):
                words = message.split()
                message_words.extend(words)

        counter = Counter(message_words)
        results_post[label] = counter.most_common(20) #top 20
    
    print("\n°° Top 20 palabras frecuentes en spam y ham post nltk °°")
    print("\n- SPAM:")
    print(f"{'#':<4} {'Palabra':<20} {'Frecuencia':<12}")
    for i, (word, freq) in enumerate(results_post['spam'], 1):
        print(f"{i:<4} {word:<20} {freq:<12}")
    
    print("\n- HAM:")
    print(f"{'#':<4} {'Palabra':<20} {'Frecuencia':<12}")
    for i, (word, freq) in enumerate(results_post['ham'], 1):
        print(f"{i:<4} {word:<20} {freq:<12}")

    #diccionarions post
    spam_dic_post = dict(results_post['spam'])
    ham_dic_post = dict(results_post['ham'])
    #sets posts
    spam_set_post = set(spam_dic_post.keys())
    ham_set_post = set(ham_dic_post.keys())

    solo_spam_post = spam_set_post - ham_set_post
    solo_ham_post = ham_set_post - spam_set_post
    
    print("\n°° Palabras que solo salen en una categoría °°")
    
    if solo_spam_post:
        print(f"Solo en SPAM:")
        print(f"   {', '.join(sorted(solo_spam_post))}")
    if solo_ham_post:
        print(f"\nSolo en HAM:")
        print(f"   {', '.join(sorted(solo_ham_post))}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7))
    #spam
    words_spam_post = [p[0] for p in results_post['spam'][:20]]
    frecuencias_spam_post = [p[1] for p in results_post['spam'][:20]]
    ax1.barh(words_spam_post, frecuencias_spam_post, color='darkred', alpha=0.8)
    ax1.set_title("TOP 20 PALABRAS EN SPAM POST NLTK", fontsize=14, fontweight='bold')
    ax1.set_xlabel('Frecuencia', fontsize=11)
    ax1.invert_yaxis()
    #ham
    words_ham = [p[0] for p in results_post['ham'][:20]]
    frecuencias_ham = [p[1] for p in results_post['ham'][:20]]
    ax2.barh(words_ham, frecuencias_ham, color='darkgreen', alpha=0.8)
    ax2.set_title("TOP 20 PALABRAS EN HAM POST NLTK", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Frecuencia", fontsize=11)
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.show()

    #world cloud
    print("\n°° WordCloud con texto procesado °°")

    
    spam_text_proc = " ".join(nltk_df[nltk_df['Label'] == 'spam']['texto procesado'].dropna())
    ham_text_proc = " ".join(nltk_df[nltk_df['Label'] == 'ham']['texto procesado'].dropna())
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    print("\n-- WordCloud SPAM  Post NLTK--")
    wc_spam = WordCloud(width=800, height=400, background_color='white', colormap='hot', max_words=100).generate(spam_text_proc)
    ax1.imshow(wc_spam, interpolation='bilinear')
    ax1.set_title('SPAM - Stemming', fontsize=14, fontweight='bold')
    ax1.axis('off')
    print(f"- Palabras procesadas: {len(spam_text_proc.split())}")
    print(f"- Palabras únicas: {len(set(spam_text_proc.split()))}")

    print("\n-- WordCloud HAM  Post NLTK--")
    wc_ham = WordCloud(width=800, height=400, background_color='white', colormap='winter', max_words=100).generate(ham_text_proc)
    ax2.imshow(wc_ham, interpolation='bilinear')
    ax2.set_title('HAM - Stemming', fontsize=14, fontweight='bold')
    ax2.axis('off')
    print(f"- Palabras procesadas: {len(ham_text_proc.split())}")
    print(f"- Palabras únicas: {len(set(ham_text_proc.split()))}")
    
    plt.tight_layout()
    plt.show()


def main():
    print("LABORATORIO 6  --  NLP\n")

    print("-"*50)
    print("CARGA Y EXPLORACION DE DATOS")
    print("-"*50)
    initial_visualizations()
    densidades()
    frequent_words(df, 20)
    word_cloud(df)

    print("-"*50)
    print("PREPROCESAMIENTO DE TEXTO")
    print("-"*50)
    print("°° Transformaciones NLTK °°")
    transformacionesnltk(df)
    transformacion_fragmento(df)
    nltk_df = transformacionesnltk(df)

    #REPETIR CARGA Y EXPLORACION DE DATOS
    print("-"*50)
    print("ANALISIS POSTERIOR PREPROCESAMIENTO")
    print("-"*50)
    analisis_post_preprocesamiento(nltk_df)


if __name__ == "__main__":
    main()