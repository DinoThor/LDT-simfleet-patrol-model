import asyncio
import json
import logging
import tempfile
from typing import Dict, Union, AsyncIterator, Any, List

from kserve import InferRequest, InferResponse, Model, model_server, ModelServer
from kserve.protocol.grpc.grpc_predict_v2_pb2 import ModelInferRequest
from pyjabber.server import Server
from pyjabber.server_parameters import Parameters
from simfleet.config.settings import SimfleetConfig
from uuid import uuid4

from simfleet.simulator import SimulatorAgent

ROUTE_PREFIX = "ROUTE_"
EMERGENCIES_COORDS_KEY = "EMERGENCIES_COORDS"

class BadParametersException(Exception):
    pass

class PatrolRoutingModel(Model):
    """
    A KServe model class to wrap a simfleet model
    orientated to cover the DVRP in the context of police patrol
    routing (PPRP)
    """
    def __init__(self, name: str):
        """
        Initializes the PatrolRoutingModel.

        Args:
            name (str): The name of the model.
        """
        super().__init__(name)
        self.name = name
        self.server_instance = None
        self.server_task = None
        self.load()

    def get_input_types(self) -> List[Dict]:
        return [
            {
                "name": "ROUTE_<id>",
                "shape": [-1, 2],
                "datatype": "FP64"
            },
            {
                "name": "EMERGENCIES_COORDS",
                "shape": [-1, 2],
                "datatype": "FP64"
            }
        ]

    def get_output_types(self) -> List[Dict]:
        return [
            {
                "name": "predictions",
                "shape": [1],
                "datatype": "BINARY"
            }
        ]

    def load(self):
        """
        This method is called once upon server startup.
        """
        self.ready = True

    async def predict(self,
                payload: Union[Dict, InferRequest, ModelInferRequest],
                headers: Dict[str, str] = None,
                response_headers: Dict[str, str] = None,
                ) -> Union[Dict, InferResponse, AsyncIterator[Any]]:

        """
        Handles the inference request.

        Args:
            payload (Dict): The request payload, expected to follow KServe V2 format.
            headers (Dict): Request headers.
            response_headers (Dict): Response headers.

        Returns:
            Dict: The response payload with the prediction.
        """
        parameters = payload.parameters
        inputs = payload.inputs

        routes = [
            item
            for item in inputs
            if item.name.startswith(ROUTE_PREFIX)
        ]

        try:
            patrols = json.loads(parameters["patrols"])
            emergency_delay = parameters["emergencyDelay"].split(";")
        except KeyError:
            raise BadParametersException("Bad request, missing <patrols> or <emergencyDelay> on \"parameters\"")

        emergencies = [i for i in inputs if i.name == EMERGENCIES_COORDS_KEY]

        if len(emergencies) > 1:
            raise BadParametersException("Bad request")
        emergencies = emergencies[0]

        if len(emergencies.data) != len(emergency_delay):
            raise BadParametersException("Number of elements in emergencyDelay is {}, and number of emergencies is {}. They must be identical"
                                         .format(len(emergency_delay), len(emergencies)))

        config = {
            "simulation_name": "kserve_sim",
            "max_time": parameters.get("max_time", 600),
            "transport_strategy": "simfleet.common.lib.services.strategies.police.FSMPoliceBehaviour",
            "customer_strategy": "simfleet.common.lib.customers.strategies.emergency.EmergencyBehaviour",
            "mobility_metrics": "simfleet.metrics.lib.policestatistics.PoliceStatisticsClass",
            "fleetmanager_strategy": "simfleet.common.lib.fleet.strategies.patrolmanager.PatrolCoordinatorBehaviour",
            "fleetmanager_name": "fleetmanager",
            "fleetmanager_password": "fleetmanager_passwd",
            "host": "localhost",
            "route_host": "http://osrm.gti-ia.upv.es/spain/",
            "xmpp_port": 5222,
            "http_port": 9000,
            "http_ip": "localhost",
            "fleets": [
                {
                    "name": "coordinator1",
                    "password": "secretpassword",
                    "fleet_type": "taxi"
                }
            ],
            "transports": [],
            "customers": [],
            "lines": []
        }

        print(f"Creating {len(routes)} routes")
        for i in range(len(routes)):
            config["lines"].append({
                "id": i + 1,
                "line_type": "end-to-end",
                "stops": routes[i].data
            })
            base = routes[i].data[0]

            print(f"Route {i + 1} with base {base} created")

            route_patrols = [
                key
                for key, value in patrols.items()
                if value.get("route", "") == routes[i].name
            ]

            for patrol in route_patrols:
                config["transports"].append({
                    "class": "simfleet.common.lib.services.models.police.PolicePatrolAgent",
                    "position": base,
                    "name": patrol,
                    "password": "secret",
                    "speed": parameters.get("speed", 800),
                    "fleet_type": "taxi",
                    "line": int(config["lines"][i]["id"]),
                    "optional": {
                        "fleet": "coordinator1@localhost"
                    }
                })
                print(f"Patrol [{patrol}] created and assigned to route {routes[i].name}")

        for i in range(len(emergencies.data)):
            config["customers"].append({
                    "class": "simfleet.common.lib.customers.models.emergency.EmergencyAgent",
                    "position": emergencies.data[i],
                    "destination": emergencies.data[i],
                    "name": f"emergency_{i}",
                    "password": "secret",
                    "fleet_type": "taxi",
                    "delay": int(emergency_delay[i]),
            })
            print(f"Emergency {config["customers"][i].get("name", i + 1)} created with delay of {config["customers"][i].get("delay", 0)}")

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w+", encoding="utf-8") as tmp:
            json.dump(config, tmp)
            tmp.flush()
            tmp_path = tmp.name

            simfleet_config = SimfleetConfig(filename=tmp_path, verbose=4, max_time=20)
            simulator_name = "simulator_{}@{}".format(
                simfleet_config.simulation_name, simfleet_config.host
            )
            simulator = SimulatorAgent(
                config=simfleet_config,
                agentjid=simulator_name,
                password=simfleet_config.simulation_password
            )

            print("Starting XMPP server instance")
            try:
                logging.getLogger('pyjabber').setLevel(logging.WARNING)

                self.server_instance = Server(Parameters(
                    database_in_memory=True
                ))
                server_task = asyncio.create_task(
                    self.server_instance.start()
                )
                await self.server_instance.ready.wait()

                print("XMPP server ready")

                print("Starting simulation")
                await simulator.start()
                simulator.run()

                while not simulator.is_simulation_finished():
                    await asyncio.sleep(1)

                await simulator.stop()
            finally:
                server_task.cancel()
                await server_task

            with open('simfleet_metrics_patrol.json', 'r') as f:
                return {
                    "model_name": "patrol-sim",
                    "id": str(uuid4()),
                    "outputs": [{
                        "name": "predictions",
                        "shape": [1],
                        "datatype": "BYTES",
                        "data": [json.dumps(json.load(f))]
                    }]
                }

if __name__ == "__main__":
    parser = model_server.parser
    args, _ = parser.parse_known_args()
    
    model = PatrolRoutingModel(args.model_name)
    ModelServer().start([model])