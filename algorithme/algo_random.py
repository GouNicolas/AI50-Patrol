import random

def choisir_destination(self, agents, TEMPS_SIMULATION):

    # Choix aléatoire du voisin
    liaison = random.choice(self.noeud_actuel.liaisons)
    self.partir_vers(liaison)









