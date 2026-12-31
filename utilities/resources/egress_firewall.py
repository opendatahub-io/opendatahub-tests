# Generated using https://github.com/RedHatQE/openshift-python-wrapper/blob/main/class_generator/README.md


from typing import Any

from ocp_resources.exceptions import MissingRequiredArgumentError
from ocp_resources.resource import NamespacedResource


class EgressFirewall(NamespacedResource):
    """
        EgressFirewall describes the current egress firewall for a Namespace.
    Traffic from a pod to an IP address outside the cluster will be checked against
    each EgressFirewallRule in the pod's namespace's EgressFirewall, in
    order. If no rule matches (or no EgressFirewall is present) then the traffic
    will be allowed by default.
    """

    api_group: str = NamespacedResource.ApiGroup.K8S_OVN_ORG

    def __init__(
        self,
        egress: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        r"""
        Args:
            egress (list[Any]): a collection of egress firewall rule objects

        """
        super().__init__(**kwargs)

        self.egress = egress

    def to_dict(self) -> None:

        super().to_dict()

        if not self.kind_dict and not self.yaml_file:
            if self.egress is None:
                raise MissingRequiredArgumentError(argument="self.egress")

            self.res["spec"] = {}
            _spec = self.res["spec"]

            _spec["egress"] = self.egress

    # End of generated code
