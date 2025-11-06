import csv
import itertools
import sys

PROBS = {
    # Unconditional probabilities for having gene
    "gene": {2: 0.01, 1: 0.03, 0: 0.96},
    "trait": {
        # Probability of trait given two copies of gene
        2: {True: 0.65, False: 0.35},
        # Probability of trait given one copy of gene
        1: {True: 0.56, False: 0.44},
        # Probability of trait given no gene
        0: {True: 0.01, False: 0.99},
    },
    # Mutation probability
    "mutation": 0.01,
}


def main():

    # Check for proper usage
    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")
    people = load_data(sys.argv[1])

    # Keep track of gene and trait probabilities for each person
    probabilities = {
        person: {"gene": {2: 0, 1: 0, 0: 0}, "trait": {True: 0, False: 0}}
        for person in people
    }

    # Loop over all sets of people who might have the trait
    names = set(people)
    for have_trait in powerset(names):

        # Check if current set of people violates known information
        fails_evidence = any(
            (
                people[person]["trait"] is not None
                and people[person]["trait"] != (person in have_trait)
            )
            for person in names
        )
        if fails_evidence:
            continue

        # Loop over all sets of people who might have the gene
        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):

                # Update probabilities with new joint probability
                p = joint_probability(people, one_gene, two_genes, have_trait)
                update(probabilities, one_gene, two_genes, have_trait, p)

    # Ensure probabilities sum to 1
    normalize(probabilities)

    # Print results
    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value in probabilities[person][field]:
                p = probabilities[person][field][value]
                print(f"    {value}: {p:.4f}")


def load_data(filename):
    """
    Load gene and trait data from a file into a dictionary.
    File assumed to be a CSV containing fields name, mother, father, trait.
    mother, father must both be blank, or both be valid names in the CSV.
    trait should be 0 or 1 if trait is known, blank otherwise.
    """
    data = dict()
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] or None,
                "father": row["father"] or None,
                "trait": (
                    True
                    if row["trait"] == "1"
                    else False if row["trait"] == "0" else None
                ),
            }
    return data


def powerset(s):
    """
    Return a list of all possible subsets of set s.
    """
    s = list(s)
    return [
        set(s)
        for s in itertools.chain.from_iterable(
            itertools.combinations(s, r) for r in range(len(s) + 1)
        )
    ]


def joint_probability(people, one_gene, two_genes, have_trait):
    joint = 1
    mutation = PROBS["mutation"]
    gene = dict()
    trait = dict()
    # Assign genes & trait for people
    for person, _ in people.items():
        if person in one_gene:
            gene[person] = 1
        elif person in two_genes:
            gene[person] = 2
        else:
            gene[person] = 0
        trait[person] = True if person in have_trait else False

    # compute joint probability
    for person, values in people.items():
        genes_person = gene[person]
        # If no father or mother then, use the generic probability
        if not values["father"] or not values["mother"]:
            p_gene = PROBS["gene"][genes_person]
        else:
            # assign pass probabilities
            gene_number_mother = gene[values["mother"]]
            gene_number_father = gene[values["father"]]

            # father
            if gene_number_father == 2:
                pass_father = 1 - mutation
            elif gene_number_father == 1:
                pass_father = 0.5
            else:
                pass_father = mutation

            # mother
            if gene_number_mother == 2:
                pass_mother = 1 - mutation
            elif gene_number_mother == 1:
                pass_mother = 0.5
            else:
                pass_mother = mutation

            # computer the p(P_genes | Parents)
            if genes_person == 2:
                p_gene = pass_father * pass_mother
            elif genes_person == 1:
                p_gene = (
                    pass_mother * (1 - pass_father) + (1 - pass_mother) * pass_father
                )
            else:
                p_gene = (1 - pass_father) * (1 - pass_mother)

        joint *= p_gene * PROBS["trait"][genes_person][trait[person]]

    return joint


def update(probabilities, one_gene, two_genes, have_trait, p):
    """
    Add to `probabilities` a new joint probability `p`.
    Each person should have their "gene" and "trait" distributions updated.
    Which value for each distribution is updated depends on whether
    the person is in `have_gene` and `have_trait`, respectively.
    """
    gene_count = dict()
    trait = dict()
    for person, _ in probabilities.items():
        if person in one_gene:
            gene_count[person] = 1
        elif person in two_genes:
            gene_count[person] = 2
        else:
            gene_count[person] = 0
        trait[person] = True if person in have_trait else False

    for person, _ in probabilities.items():
        probabilities[person]["gene"][gene_count[person]] += p
        probabilities[person]["trait"][trait[person]] += p


def normalize(probabilities):
    """
    Update `probabilities` such that each probability distribution
    is normalized (i.e., sums to 1, with relative proportions the same).
    """
    for person in probabilities:
        # totals
        gene_total = sum(probabilities[person]["gene"].values())
        trait_total = sum(probabilities[person]["trait"].values())

        # defend against zero totals (shouldn't happen if enumeration ran)
        if gene_total > 0:
            for g in probabilities[person]["gene"]:
                probabilities[person]["gene"][g] /= gene_total

        if trait_total > 0:
            for t in probabilities[person]["trait"]:
                probabilities[person]["trait"][t] /= trait_total


if __name__ == "__main__":
    main()
