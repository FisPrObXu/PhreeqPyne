"""Restore the saved secondary-master permutation without changing membership."""
from . import cells as hot

ORDER = "a4fe1a05d720b678e668ac7c2edd90b109fd17f9de0525543b52652026c346f4"


def swaps(actual, target):
    """Only permute secondary elements, never edit the active basis or membership."""
    plan = []
    for row,(left,right) in enumerate(zip(actual.split(";"),target.split(";"),strict=True)):
        if left==right:
            continue
        if not left.startswith("10:") or not right.startswith("10:"):
            raise ValueError("changed equilibrium topology")
        names,goal = (s[3:].rstrip(",").split(",") for s in (left,right))
        hot.require(len(set(names))==len(names) and sorted(names)==sorted(goal)
                    and all(names), "changed species membership")
        hot.require(names[0]==goal[0], "changed primary")
        for i in range(1,len(names)):
            if names[i]!=goal[i]:
                j=names.index(goal[i],i+1)
                plan.append((row,i,j))
                names[i],names[j]=names[j],names[i]
    return plan
