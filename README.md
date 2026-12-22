# ANN-Taguchi-Breast-Cancer
Python reimplementation of Rahman et al. (2021) for breast cancer classification using Artificial Neural Networks and the Taguchi method on the WDBC dataset.

# Classification des tumeurs mammaires par réseau de neurones et méthode de Taguchi
[Article de Rahman et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/) · [Données UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)


## 1. Objectif et résultats annoncés dans le résumé

### Que cherchent à faire les auteurs ?

Les auteurs veulent construire un réseau de neurones artificiels (ANN) capable de prédire si une tumeur mammaire est **bénigne ou maligne** à partir des mesures du jeu de données WDBC.

### Pourquoi le nombre de neurones est-il important ?

La question centrale est la suivante. **Combien de neurones faut-il placer dans l’unique couche cachée pour que le réseau classe correctement de nouveaux cas ?**

| Nombre de neurones | Effet possible |
| --- | --- |
| Trop peu | **Sous-apprentissage** (*underfitting*). Le modèle est trop simple pour apprendre les relations utiles entre les mesures et le diagnostic. |
| Trop de neurones | **Surapprentissage** (*overfitting*). Le modèle risque de mémoriser des particularités des exemples d’entraînement et de moins bien classer de nouveaux cas. |
| Nombre adapté | **Meilleure généralisation**. Le modèle apprend des relations qui restent utiles sur des observations inédites. |

### Comment les auteurs choisissent-ils la taille de la couche cachée ?

Ils utilisent la **méthode de Taguchi** pour organiser les essais. Ils comparent les performances en validation de plusieurs tailles de couche cachée et de plusieurs répartitions des données.

### Quels résultats les auteurs rapportent-ils ?

- **Architecture** — Une seule couche cachée de **15 neurones**.
- **Répartition retenue** — 70 % pour l’entraînement, 15 % pour la validation et 15 % pour le test interne.
- **Exactitude moyenne en test** (*accuracy*) — **98,8 %** sur 30 simulations.
- **Comparaison** — Les auteurs confrontent ce score aux résultats publiés de sept modèles issus de travaux antérieurs. Leur réseau obtient le score le plus élevé de cette comparaison.


*Repères dans l’article* — Résumé p. 1, tableau 2 p. 8–9, découpage des données p. 14, tableau 3 p. 15 et tableau 6 p. 22.

## 2. Architecture du réseau ANN · Page 3

La figure 1 de l’article présente les trois couches d’un réseau de neurones. Le schéma ci-dessous applique cette architecture au modèle de notre notebook.

![Figure 1 — Réseau ANN avec 30 entrées, 15 neurones cachés et 2 sorties](<./firgure1-Architecture du réseau ANN.png>)

*Figure 1 — Architecture du réseau ANN réimplémenté. Les points de suspension indiquent les entrées et les neurones omis pour faciliter la lecture. Chaque neurone caché reçoit les 30 entrées et transmet son résultat aux deux neurones de sortie.*

### A. Input Layer — Couche d’entrée

Pour chaque observation, le réseau reçoit **30 caractéristiques** calculées à partir d’une image des noyaux cellulaires. Parmi elles figurent le rayon, la texture, le périmètre et la surface. Ces 30 valeurs forment le vecteur d’entrée $x = (x_1, \ldots, x_{30})$.

#### Du jeu de données aux 30 entrées

**Dans l’article** — La figure 1 (p. 3) situe la couche d’entrée. Les pages 5 et 6 décrivent les 569 observations, l’identifiant, le diagnostic et les 30 mesures. La page 14 mentionne 31 entrées sans identifier la dernière. Le notebook utilise les 30 mesures documentées. L’identifiant est exclu et le diagnostic sert de réponse attendue.


```python
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17)
X = breast_cancer_wisconsin_diagnostic.data.features
y = breast_cancer_wisconsin_diagnostic.data.targets
```

1. `fetch_ucirepo(id=17)` télécharge le jeu de données WDBC depuis le dépôt UCI.
2. `X` contient les mesures. Chaque ligne correspond à une observation et chaque colonne à une caractéristique.
3. `y` contient le diagnostic connu de chaque observation, utilisé pour apprendre et vérifier les prédictions.

```python
X = X.to_numpy(dtype=float)
assert X.shape == (569, 30) and np.isfinite(X).all()
```

1. `to_numpy(dtype=float)` transforme les mesures en un tableau de nombres décimaux utilisable par le réseau.
2. `assert` vérifie que le tableau a 569 lignes et 30 colonnes. La seconde condition vérifie que toutes les valeurs sont finies, sans valeur manquante ni infinie.

**Dans le notebook · cellule 11, essais du tableau 2**

```python
A = preparer(tous)
```

La fonction `preparer` retire les colonnes constantes et ramène les mesures du bloc de référence entre −1 et 1. Le tableau obtenu, `A`, est celui que reçoit le réseau. Ces opérations correspondent à `removeconstantrows` et `mapminmax` dans le supplément MATLAB S1.

### B. Hidden Layer — Couche cachée

Les **15 neurones** de cette couche apprennent à combiner les caractéristiques pour distinguer les deux classes. Chaque neurone effectue deux opérations.

**1. Calculer une somme pondérée et ajouter un biais**

$$
z = w_1 x_1 + w_2 x_2 + \dots + w_{30} x_{30} + b
$$

Chaque $x_i$ représente une caractéristique. Le poids $w_i$ détermine sa contribution au calcul et le biais $b$ décale la somme. Chaque neurone apprend ses propres poids et son propre biais pendant l’entraînement.

**2. Appliquer la fonction d’activation**

$$
H = \tanh(z)
$$

La tangente hyperbolique transforme la somme en une valeur comprise entre $-1$ et $1$. Cette transformation permet au réseau d’apprendre des relations non linéaires entre les caractéristiques. Les 15 valeurs obtenues passent ensuite à la couche de sortie.

#### Comment les 15 neurones effectuent-ils le calcul ?

**Dans l’article** — La page 9 explique les poids et les biais. La page 10 décrit une activation sigmoïde et la figure 3 (p. 12) illustre les 15 neurones cachés. Le texte ne précise pas la variante de sigmoïde. Le notebook utilise la tangente hyperbolique, une sigmoïde symétrique.

**Dans le notebook · cellule 13, choix du modèle publié**

```python
optimum_article = maxima(plan, 'Val. article')
choix = optimum_article.iloc[0]
h_article = int(choix['Neurones'])
```

1. `maxima` recherche la meilleure exactitude de validation dans la colonne des résultats publiés du tableau 2 (p. 8–9).
2. `iloc[0]` récupère la ligne gagnante. Dans le tableau publié, une seule ligne atteint le maximum.
3. `int` convertit le nombre de neurones en entier. On obtient `h_article = 15`. Ce choix vient de l’article. Le notebook calcule séparément le meilleur résultat de nos essais dans `optimum_local`.

**Dans le notebook · cellule 6, fonction `reseau`**

```python
k = A.shape[1] * h
W, b = w[:k].reshape(-1, h), w[k:k+h]
H = np.tanh(A @ W + b)
```

1. `A.shape[1]` donne le nombre d’entrées et `h` le nombre de neurones cachés. Leur produit donne le nombre de poids entre ces couches, soit **30 × 15 = 450**.
2. Le vecteur `w` contient tous les paramètres du réseau. Cette ligne en extrait la matrice `W` de 30 × 15 poids et les 15 biais `b`. Chaque colonne de `W` correspond à un neurone.
3. Le symbole `@` indique une multiplication de matrices. `A @ W + b` calcule les sommes pondérées avec les biais, puis `np.tanh` applique la fonction d’activation. Pour une observation, `H` contient **15 valeurs**, une par neurone.

### C. Output Layer — Couche de sortie

Les deux neurones de sortie calculent un score pour chaque classe. La fonction **Softmax** transforme ces deux scores en probabilités dont la somme vaut 1.

| Classe | Probabilité dans cet exemple |
| --- | ---: |
| Bénigne | 0,92 |
| Maligne | 0,08 |

Dans cet exemple fictif, le modèle prédit la classe **bénigne**, car 0,92 est supérieur à 0,08.

#### Comment le réseau choisit-il une classe ?

**Dans l’article** — La page 10 présente Softmax. La page 11 indique que la couche de sortie contient deux neurones, visibles dans la figure 3 (p. 12).

**Dans le notebook · cellule 4, ordre des classes**

```python
y = y.iloc[:, 0].map({'B': 0, 'M': 1}).to_numpy(dtype=int)
T = np.eye(2)[y]
classes = ['Bénigne', 'Maligne']
```

1. `map` remplace le diagnostic bénin `B` par 0 et le diagnostic malin `M` par 1.
2. `np.eye(2)[y]` représente chaque diagnostic par deux valeurs. La cible vaut `[1, 0]` pour une tumeur bénigne et `[0, 1]` pour une tumeur maligne.
3. `classes` donne le nom associé à chaque indice. La première sortie correspond à « Bénigne » et la seconde à « Maligne ».

**Dans le notebook · cellule 6, fonction `reseau`**

```python
V, c = w[k+h:-2].reshape(h, 2), w[-2:]
logits = H @ V + c
P = np.exp(logits - logits.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
if cible is None:
    return P
```

1. `V` contient les **15 × 2 = 30 poids** reliant la couche cachée aux sorties. `c` contient les deux biais de sortie.
2. `H @ V + c` calcule deux scores bruts, appelés *logits*, pour chaque observation.
3. `np.exp` calcule l’exponentielle de chaque score. Soustraire le plus grand score de la ligne évite les dépassements numériques sans changer les probabilités finales.
4. `P /= P.sum(1, keepdims=True)` divise chaque valeur par la somme des deux valeurs de sa ligne. Les probabilités totalisent 1. Les lignes 3 et 4 réalisent ensemble **Softmax**.
5. `if cible is None` vérifie si on demande une prédiction sans fournir de diagnostic attendu.
6. `return P` renvoie alors les deux probabilités de chaque observation.

**Dans le notebook · cellule 23, prédiction pendant la validation croisée**

```python
classes_predites = pred.argmax(axis=1)
```

Ici, `pred` contient les probabilités renvoyées par le réseau. `argmax(axis=1)` cherche, pour chaque ligne, l’indice de la probabilité la plus élevée. Avec `[0.92, 0.08]`, il renvoie **0**, qui correspond à **Bénigne**.



## 3. Page 4 · Qu’ont déjà essayé les autres chercheurs ?

Dans la partie *Related studies* (« travaux antérieurs »), les auteurs se posent deux questions.

- **Comment choisir les réglages d’un réseau ?** D’autres équipes ont déjà utilisé la méthode de Taguchi pour organiser des essais et comparer différents réglages.
- **Quels résultats peut-on obtenir sur des tumeurs mammaires ?** Plusieurs équipes ont essayé de prédire si une tumeur était bénigne ou maligne. Elles ont utilisé des méthodes différentes.

Voici trois exemples de la page 4. L’**exactitude** (*accuracy*) est le pourcentage de cas correctement classés.

| Étude | Idée simple | Exactitude publiée |
| --- | --- | ---: |
| Zheng et al. (2014) | Regrouper les observations similaires, puis utiliser un classificateur SVM. | 97,38 % |
| Salama et Abdelhalim (2012) | Comparer plusieurs méthodes et retenir le meilleur résultat, obtenu avec SMO. | 97,70 % |
| Xue et al. (2014) | Combiner une méthode d’optimisation (PSO) et un classificateur qui regarde les cas voisins (KNN). | 92,98 % |

**Que faut-il retenir ?** Les chercheurs avaient déjà obtenu de bons résultats. Rahman et ses collègues cherchent à savoir si un meilleur choix du nombre de neurones peut encore améliorer la classification.

### Où retrouve-t-on ces études dans le notebook ?

**Cellule 33 · Comparaison bibliographique, tableau 6 de la page 22**

La page 4 présente plusieurs études. Les auteurs en retiennent certaines pour leur comparaison finale. Par exemple, Salama et Xue figurent dans le tableau 6, tandis que Zheng est cité dans le texte seulement. Le notebook reprend les sept références du tableau 6 et le résultat de Rahman.

```python
references = pd.Series({'Aalaei (2016) · GA-ANN':96.5, 'Salama et Abdelhalim (2012) · SMO':97.7,
    'Xue (2014) · PSO':92.98, 'Nekkaa et Boughaci (2015) · MA+SVM':97.88,
    'Quy (2020) · APSO-NN':98.24, 'Amrane (2018) · KNN':97.51,
    'Abdar (2020) · SV-NB-3-MetaClassifier':98.07, 'Rahman (2021) · IANN':98.8})
display(pd.DataFrame({'Article (%)':references, 'IANN obtenu − référence (points)':moy30-references}).round(2))
```

1. `references = pd.Series(...)` crée une liste de scores. Chaque score porte le nom de son étude. Les quatre premières lignes de code forment une seule instruction.
2. `pd.DataFrame(...)` prépare un tableau. La première colonne contient les scores publiés.
3. `moy30 - references` calcule la deuxième colonne. On soustrait chaque score publié à la moyenne de test de nos 30 simulations.
4. `.round(2)` arrondit les résultats à deux décimales et `display` affiche le tableau.

**Exemple de lecture.** Notre réseau a obtenu 96,67 % sur 30 simulations. Pour la ligne de Salama, le calcul donne 96,67 − 97,70 = **−1,03 point**. Notre score est inférieur de 1,03 point au score publié. Comme les études peuvent utiliser des découpages différents, cet écart ne suffit pas pour conclure qu’une méthode est toujours meilleure.

> **À retenir pour l’oral** — Le tableau 6 compare des résultats déjà publiés. Les sept modèles cités ne sont pas réentraînés dans cette cellule. Les 20 classificateurs du tableau 5 font l’objet d’une expérience séparée.

## 4. Page 5 · Pourquoi choisir 15 neurones et quelles données utiliser ?

### A. Comment les auteurs arrivent-ils à leur question de recherche ?

Quy et ses collègues ont utilisé **20 neurones cachés** et obtenu **98,24 %**. Rahman et ses collègues veulent améliorer l’exactitude et trouver un moyen de choisir la taille de la couche cachée. Ils proposent **15 neurones** à la page 5. Les essais qui expliquent ce choix apparaissent plus loin, dans le tableau 2 des pages 8 et 9.

**Pourquoi essayer 15 si 20 donnent déjà un bon résultat ?** Ajouter des neurones ne garantit pas que le réseau classera mieux de nouveaux cas. Pour choisir, on lui présente des observations de validation et on regarde avec quelle taille il fait le moins d’erreurs.

### Où le code retrouve-t-il les 15 neurones ?

**Cellule 13 · Sélection par exactitude de validation**

```python
optimum_local = maxima(plan, 'Val. (%)')
optimum_article = maxima(plan, 'Val. article')
assert len(optimum_article) == 1
choix = optimum_article.iloc[0]
h_article = int(choix['Neurones'])
```

1. `optimum_local` retrouve les configurations qui ont le meilleur score de validation dans **nos essais Python**.
2. `optimum_article` fait la même recherche dans **les résultats publiés** du tableau 2.
3. `assert` vérifie qu’une seule configuration arrive en tête dans l’article.
4. `choix` récupère cette ligne du tableau.
5. `h_article` lit le nombre de neurones sur cette ligne et le convertit en nombre entier. On obtient **15**.

**Pourquoi garder les deux résultats ?** Dans l’article, 15 neurones avec la répartition 70/15/15 donnent 98,30 % en validation. Dans notre exécution, cette configuration donne 97,65 %, alors que plusieurs autres atteignent 98,25 %. On garde les 15 neurones pour évaluer le même modèle que les auteurs. Notre expérience ne montre pas que cette configuration est la meilleure.

### B. Quelles données entrent dans le réseau ?

En bas de la page 5, la partie *Materials & Methods* commence. Les auteurs présentent le jeu de données **Wisconsin Diagnostic Breast Cancer (WDBC)**, disponible sur le dépôt UCI. 

| Donnée | À quoi sert-elle ? | Dans le code |
| --- | --- | --- |
| 1 identifiant | Reconnaître le dossier. | Exclu des entrées du réseau |
| 30 mesures | Décrire les noyaux cellulaires, par exemple leur rayon et leur texture. | `X` |
| 1 diagnostic | Indiquer la réponse attendue, bénigne ou maligne. | `y` |

Le fichier d’origine contient donc **32 colonnes**, dont **30 entrées** pour le réseau. Donner le diagnostic au réseau avec les mesures reviendrait à lui donner la réponse à la question.

**Cellule 3 · Chargement des données UCI**

```python
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17)
X = breast_cancer_wisconsin_diagnostic.data.features
y = breast_cancer_wisconsin_diagnostic.data.targets
```

1. `fetch_ucirepo(id=17)` récupère le jeu WDBC. Le nombre 17 est son numéro dans le dépôt UCI.
2. `.data.features` place les 30 mesures de chaque observation dans `X`.
3. `.data.targets` place les diagnostics connus dans `y`.

— Les études précédentes ont montré que plusieurs méthodes pouvaient bien classer les tumeurs. Les auteurs cherchent alors à choisir le nombre de neurones cachés avec la méthode de Taguchi. Ils utilisent les 30 mesures de WDBC pour prédire le diagnostic.
