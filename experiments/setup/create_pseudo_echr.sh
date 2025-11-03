
generation_steerings=(
    "neutral"
    "lean-applicant"
    "lean-state"
)

for generation_steering in "${generation_steerings[@]}"; do

    args=(
        -m src.pseudo.generation
        --generation_steering "$generation_steering"
        # --overwrite
        # --test
    )

    python "${args[@]}"

done