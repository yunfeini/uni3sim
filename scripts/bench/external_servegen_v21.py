"""Use the V20 matched external harness with a frozen V21 actor."""

import external_servegen_v20 as harness
import train_servegen_v21 as train

if __name__ == "__main__":
    harness.run(harness.ref.train.options(), train, "V21", "renew")
