Méthode Taguchi

A. C'est quoi la méthode Taguchi ?
La méthode Taguchi est une méthode statistique de planification des expériences permettant d'étudier l'influence de différents paramètres sur les performances d'un système.

Dans notre projet, nous nous intéressons principalement à deux paramètres.
- Le nombre de neurones dans la couche cachée.
- La répartition des données.
Le critère principal de sélection est l'accuracy de validation.

B. Comprendre le tableau 1 (page 7)
Tu trouves 20 colonnes :
F1, F2, F3, ..., F20
Et 21 lignes d'expériences.

D'après l'interprétation de ce tableau dans le notebook : 
- 1 signifie que le facteur est sélectionné.
- 0 signifie que le facteur n'est pas sélectionné.
Par exemple, lorsque F15 est actif, on considère une architecture de 15 neurones cachés.