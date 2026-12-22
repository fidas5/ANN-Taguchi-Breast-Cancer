# 1 · Comprendre et répartir les données WDBC

**Pages 5 et 6** · [Article de Rahman et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/) · [Données UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) · [Notebook](../WDBC_ANN_Taguchi.ipynb) · [Présentation générale](../Notes_ANN_Taguchi.md)


## 1. Page 5 · Que cherche-t-on à prédire ?

Une ligne du jeu WDBC représente un prélèvement. Les chercheurs ont mesuré les noyaux cellulaires sur une image de ce prélèvement. Le réseau reçoit ces mesures et doit prédire si la tumeur est **bénigne** ou **maligne**.

| Dans le fichier | Rôle | Dans le notebook |
| --- | --- | --- |
| 1 identifiant | Retrouver le dossier | Exclu des entrées |
| 30 mesures | Décrire les noyaux cellulaires | `X` |
| 1 diagnostic | Donner la réponse attendue | `y` |

**Pourquoi 32 colonnes et seulement 30 entrées ?** L’identifiant sert à reconnaître le dossier. Le diagnostic est la réponse que le réseau doit apprendre à prédire. Il reste donc 30 mesures à lui donner.

### Cellule 2 · Installer la bibliothèque

```python
%pip install -q ucimlrepo
```

- `%pip install ucimlrepo` installe la bibliothèque qui permet de récupérer les données UCI dans l’environnement du notebook.
- `-q` réduit le nombre de messages affichés. Une connexion Internet est nécessaire pour le téléchargement.

### Cellule 3 · Charger les données

```python
from ucimlrepo import fetch_ucirepo
```

```python
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17)
X = breast_cancer_wisconsin_diagnostic.data.features
y = breast_cancer_wisconsin_diagnostic.data.targets

print(breast_cancer_wisconsin_diagnostic.metadata)
print(breast_cancer_wisconsin_diagnostic.variables)
```

1. `from ucimlrepo import fetch_ucirepo` rend la fonction de téléchargement disponible.
2. `fetch_ucirepo(id=17)` récupère WDBC. Le nombre **17** désigne le jeu de données dans le catalogue UCI.
3. `X` reçoit le tableau des mesures. Chaque ligne représente un prélèvement et chaque colonne une mesure.
4. `y` reçoit les diagnostics connus, dans le même ordre que les lignes de `X`.
5. Le premier `print` affiche la fiche du jeu de données, notamment son nom et sa provenance.
6. Le second `print` affiche la liste des variables et leur rôle. Cherche les mentions `ID`, `Feature` et `Target`.

## 2. Page 6 · Comment passe-t-on de 10 caractéristiques à 30 mesures ?

| Nom anglais | Ce que l’on mesure |
| --- | --- |
| Radius | La distance moyenne entre le centre du noyau et son contour |
| Texture | Les variations de gris dans l’image du noyau |
| Perimeter | La longueur du contour |
| Area | La surface du noyau |
| Smoothness | Les petites variations du rayon le long du contour |
| Compactness | Le rapport entre le périmètre au carré et la surface, moins un |
| Concavity | L’importance des creux du contour |
| Concave points | Le nombre de parties creuses du contour |
| Symmetry | La symétrie de la forme |
| Fractal dimension | La complexité du contour |

La page 6 énumère ces dix caractéristiques. La description UCI précise que chacune est résumée de trois façons. Prenons le rayon.

| Colonne UCI | Signification |
| --- | --- |
| `radius1` | Rayon moyen des noyaux observés |
| `radius2` | Erreur standard du rayon, qui indique la précision de la moyenne estimée |
| `radius3` | Moyenne des trois plus grands rayons observés |

Le même calcul existe pour les neuf autres caractéristiques. On obtient **10 × 3 = 30 variables**. Elles sont déjà calculées dans WDBC. Le notebook les charge directement.

### Cellule 4 · Préparer les diagnostics et vérifier les données

La page 6 emploie la lettre **N** pour « normal ». Le fichier UCI utilise **B** pour *benign* et **M** pour *malignant*. Le code suit les lettres du fichier.

```python
assert y.shape == (569, 1) and set(y.iloc[:, 0]) == {'B', 'M'}
X = X.to_numpy(dtype=float)
y = y.iloc[:, 0].map({'B': 0, 'M': 1}).to_numpy(dtype=int)
T = np.eye(2)[y]
classes = ['Bénigne', 'Maligne']
assert X.shape == (569, 30) and np.isfinite(X).all()
assert np.bincount(y).tolist() == [357, 212]
print(f'{len(X)} observations · {X.shape[1]} variables · {np.isnan(X).sum()} valeur manquante')
display(pd.DataFrame({'Effectif': np.bincount(y)}, index=classes))
```

| Ligne | Explication simple |
| --- | --- |
| 1 · `assert y.shape` | Vérifie qu’il y a 569 diagnostics dans une colonne et que les seules valeurs sont B et M. Si la vérification échoue, Python s’arrête. |
| 2 · `X.to_numpy` | Transforme les mesures en tableau de nombres décimaux pour les calculs du réseau. |
| 3 · `y.iloc[:, 0]` | Prend la colonne des diagnostics. `map` remplace B par 0 et M par 1. |
| 4 · `T = np.eye(2)[y]` | Prépare une réponse pour chacune des deux sorties du réseau. B devient `[1, 0]` et M devient `[0, 1]`. |
| 5 · `classes` | Associe le nom « Bénigne » à 0 et « Maligne » à 1. |
| 6 · `assert X.shape` | Vérifie les dimensions de `X` et l’absence de nombres manquants ou infinis. |
| 7 · `np.bincount(y)` | Compte les 0 puis les 1 et vérifie les effectifs attendus. |
| 8 · `print` | Affiche le nombre d’observations, de variables et de valeurs manquantes. |
| 9 · `display` | Affiche un tableau avec le nombre de cas de chaque classe. |

**Résultat à retrouver dans le notebook**

```text
569 observations · 30 variables · 0 valeur manquante

         Effectif
Bénigne       357
Maligne       212
```

Tu peux déjà faire une vérification simple. Les **357 + 212 = 569** diagnostics correspondent bien aux 569 lignes de mesures. Pour relancer la cellule 4, relance d’abord la cellule 3, car la cellule 4 change le format de `X` et de `y`.

## 3. Page 6 · Pourquoi diviser les données en trois groupes ?

Imagine que tu prépares un examen.

- **Apprentissage** — Tu t’entraînes avec des exercices corrigés. Le réseau ajuste ses poids à partir des réponses connues.
- **Validation** — Tu fais un examen blanc pour choisir ta méthode. Ici, on compare notamment les nombres de neurones et on surveille quand arrêter l’entraînement.
- **Test** — Tu passes l’examen final. Le score sert à évaluer le réseau sur des cas qui n’ont pas servi à choisir ses poids ou sa taille.

### Cellule 10 · Les quatre répartitions étudiées

```python
L4 = np.array([[50,25,25], [60,20,20], [70,15,15], [80,10,10]])
assert np.all(L4.sum(axis=1) == 100)
display(pd.DataFrame(L4, index=range(1,5), columns=['Apprentissage (%)','Validation (%)','Test (%)']))
partitions = {'/'.join(map(str, ligne)): tuple(ligne) for ligne in L4}
```

1. `L4` contient les quatre répartitions publiées, dans l’ordre apprentissage, validation, test.
2. `sum(axis=1)` additionne les trois nombres de chaque ligne. `assert` vérifie que chaque total vaut 100 %.
3. `display` affiche les pourcentages sous forme de tableau.
4. `partitions` associe à chaque nom, comme `70/15/15`, les trois nombres à utiliser dans le calcul.

### Cellule 11 · Comment le programme choisit-il les observations ?

```python
def diviser(indices, proportions, rng):
    nv, nt = np.rint(len(indices)*np.array(proportions[1:])/100).astype(int)
    return np.split(rng.permutation(indices), [len(indices)-nv-nt, len(indices)-nt])
```

1. `diviser` reçoit les numéros des observations, les trois pourcentages et un générateur de nombres aléatoires.
2. `proportions[1:]` conserve les pourcentages de validation et de test. Le code calcule les deux effectifs puis les arrondit avec `np.rint`. Ils sont stockés dans `nv` et `nt`.
3. `rng.permutation` mélange les numéros des observations. `np.split` coupe la liste mélangée en trois groupes. L’apprentissage reçoit toutes les observations restantes.

**Exemple avec 70/15/15.** On calcule 15 % de 569, soit 85,35. Le code réserve 85 observations pour la validation et 85 pour le test. Il en reste **569 − 85 − 85 = 399** pour l’apprentissage.

| Répartition de la page 6 | Apprentissage | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| 50/25/25 | 285 | 142 | 142 | 569 |
| 60/20/20 | 341 | 114 | 114 | 569 |
| 70/15/15 | 399 | 85 | 85 | 569 |
| 80/10/10 | 455 | 57 | 57 | 569 |

Ces effectifs découlent de l’arrondi du notebook. Ils concernent les essais du tableau 2 sur les 569 observations. Plus loin, la page 14 décrit une autre étape avec 170 cas réservés au test externe et 399 cas à subdiviser. Il faut garder ces deux étapes distinctes.

**Pour vérifier dans le notebook**, exécute les cellules précédentes dans l’ordre jusqu’à la cellule 10. La cellule 11 lance aussi les entraînements du tableau 2. Tu peux simplement lire la fonction `diviser` si tu souhaites t’arrêter aux pages 5 et 6.

## 4. Fin de la page 6 · À quoi sert Taguchi ?

La méthode de Taguchi aide à organiser les essais. Les auteurs présentent trois étapes générales.

1. **Concevoir le système** — Choisir ce qu’on veut tester, ici un réseau de neurones.
2. **Choisir les paramètres** — Comparer plusieurs réglages, dont la taille de la couche cachée et les répartitions des données.
3. **Étudier les tolérances** — Examiner la sensibilité des résultats aux variations des réglages. La page 6 introduit cette idée. L’article ne fournit pas de protocole séparé pour cette étape.

La cellule 10 reprend directement les quatre répartitions de l’article. La suite, à partir de la page 7, explique comment les auteurs organisent les essais sur le nombre de neurones.

> **À retenir pour l’oral** — Nous disposons de 569 prélèvements. Pour chacun, le réseau utilise 30 mesures afin de prédire un diagnostic bénin ou malin. Les auteurs comparent quatre façons de répartir les données. L’apprentissage sert à ajuster le réseau, la validation à choisir les réglages et le test à mesurer les performances.
