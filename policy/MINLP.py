import pyomo.environ as pe
import pyomo.dae as dae
from pyomo.opt.base.solvers import SolverFactory
from model_serializer2 import StoreSpec, from_json, to_json
# import copy
import logging
import os
import matplotlib.pyplot as plt


def initialize_model(
    m: pe.ConcreteModel(),
    json_path=None,
    from_feasible: bool = False,
    feasible_model: str = '',
) -> pe.ConcreteModel():
    """
    Function that return an initialized model from an existing json file
    Args:
        m: Pyomo model that is to be initialized
        from_feasible: If initialization is made from an external file
        feasible_model: Feasible initialization path or example
    Returns:
        m: Initialized Pyomo model
    """

    wts = StoreSpec.value()

    if json_path is None:
        os.path.join(os.path.curdir)

        dir_path = os.path.dirname(os.path.abspath(__file__))

        if from_feasible:
            json_path = os.path.join(
                dir_path, feasible_model+'_initialization.json')
        else:
            json_path = os.path.join(
                dir_path, 'dsda_initialization.json')

    from_json(m, fname=json_path, wts=wts)
    return m


def generate_initialization(
    m: pe.ConcreteModel(),
    starting_initialization: bool = False,
    model_name: str = '',
    human_read: bool = True,
    wts=StoreSpec.value(),
):
    """
    Function that creates a json file for initialization based on a model m
    Args:
        m: Base Pyomo model for initializtion
        starting_intialization: Use to create "dsda_starting_initialization.json" file with a known feasible initialized model m
        model_name: Name of the model for the initialization
        human_read: Make the json file readable by a human
        wts: What to save, initially the values, but we might want something different. Check model_serializer tests for examples
    Returns:
        json_path: Path where json file is stored
    """

    dir_path = os.path.dirname(os.path.abspath(__file__))

    if starting_initialization:
        json_path = os.path.join(
            dir_path, model_name + '_initialization.json')
    else:
        if model_name != '':
            json_path = os.path.join(
                dir_path, model_name + '_initialization.json')
        else:
            json_path = os.path.join(
                dir_path, 'blank_initialization.json')

    to_json(m, fname=json_path, human_read=human_read, wts=wts)

    return json_path


def OptimizationModel(total_time=200*60*60,
                      num_elements=50):

    # Model Creation
    m = pe.ConcreteModel(name='fermentation_model')
    m.final_time = pe.Param(initialize=(total_time))

    # Sets
    # Normalized time, I want to handle final_time as a variable but not sure about some constraints yet
    m.t = dae.ContinuousSet(bounds=(0, 1))
    m.j = pe.Set(initialize=['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E',
                 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base'])  # Species
    m.e = pe.Set(initialize=['1', '2', '3'])  # Enzymes
    # Phases (Inoc is the loading phase where only LF is fed, FB is the feeding phase where both LF and C5 liquid are fed, Out is the emptying phase where nothing is fed and the reactor is emptied)
    m.phases = pe.Set(initialize=['Inoc', 'FB', 'Out'])

    # Input Variables - Feed flow for each substrate
    m.F_C5liquid = pe.Var(m.t, initialize=628*(1/60)*(1/60), within=pe.NonNegativeReals,
                          bounds=(0, 2*628*(1/60)*(1/60)), doc='C5liquid flow [kg/s]')
    m.F_liquified_fibers = pe.Var(m.t, initialize=2487*(1/60)*(1/60), within=pe.NonNegativeReals,
                                  bounds=(0, 2*2487*(1/60)*(1/60)), doc='Liquified fibers flow [kg/s]')

    # Input Parameters - Fixed concentrations of each substrate
    m.C_C5liquid = pe.Param(m.j, initialize={'CS': 1.2, 'XS': 0.5, 'LS': 0.7, 'C': 0, 'G': 10, 'X': 29.7, 'F': 0.5, 'E': 0,
                            'AC': 4.1, 'Cell': 0, 'Eth': 0, 'CO2': 0, 'ACT': 0.1, 'HMF': 0.3, 'Base': 0}, doc='C5liquid concentration [g/kg]')
    m.C_liquified_fibers = pe.Param(m.j, initialize={'CS': 50, 'XS': 1, 'LS': 78, 'C': 0, 'G': 98, 'X': 59, 'F': 0.2, 'E': 4.9,
                                    'AC': 16, 'Cell': 0, 'Eth': 0, 'CO2': 0, 'ACT': 0.1, 'HMF': 0.1, 'Base': 8.6}, doc='Liquified fibers concentration [g/kg]')

    # Initial Conditions
    m.M0_fibers = pe.Param(
        initialize=1e-8, doc='Initial liquified fibers hold up in the reactor [kg]')
    m.M0_yeast = pe.Var(initialize=147, within=pe.NonNegativeReals, bounds=(
        10, 1000), doc='Initial yeast hold up in the reactor [kg]')
    m.M0_water = pe.Param(
        initialize=2400, doc='Initial water hold up in the reactor [kg]')
    m.M0 = pe.Var(initialize=m.M0_fibers+m.M0_water+pe.value(m.M0_yeast), within=pe.NonNegativeReals, bounds=(m.M0_fibers +
                  m.M0_water+m.M0_yeast.lb, m.M0_fibers+m.M0_water+m.M0_yeast.ub), doc='Initial hold up in the reactor [kg]')
    m.Mmax = pe.Param(initialize=220000,
                      doc='Maximum hold up in the reactor [kg]')

    def _M0_def(m):
        return m.M0 == m.M0_fibers+m.M0_water+m.M0_yeast
    m.M0_def = pe.Constraint(rule=_M0_def)

    def _C0_init(m, j):
        if j == 'Cell':
            return (1000*pe.value(m.M0_yeast))/(m.M0)
        else:
            return (m.C_liquified_fibers[j]*m.M0_fibers)/(m.M0)
    m.C0 = pe.Var(m.j, within=pe.NonNegativeReals, bounds=(
        0, 1000), initialize=_C0_init, doc='Initial concentration of the components involved [g/kg]')

    def _C0_def(m, j):
        if j == 'Cell':
            return m.C0[j] == (1000*m.M0_yeast)/(m.M0)
        else:
            return m.C0[j] == (m.C_liquified_fibers[j]*m.M0_fibers)/(m.M0)
    m.C0_def = pe.Constraint(m.j, rule=_C0_def)

    # Here I will include an initial condition for the ethanol storage (variable S) but I'm making sure reactors work correctly before including control over the continuous flow out of storage

    # Variables pt. 2
    m.Fin = pe.Var(m.t, initialize=0, within=pe.NonNegativeReals, bounds=(
        # Aux. variable to specify total flow to a reactor
        0, 10), doc='Feed flow [kg/s]')
    m.Cin = pe.Var(m.t, m.j, initialize=0, within=pe.NonNegativeReals, bounds=(
        # Aux. variable for concentration
        0, 1000), doc='Feed composition [g/kg]')

    def _C_init(m, t, j):  # Variable initialization
        return pe.value(m.C0[j])
    m.C = pe.Var(m.t, m.j, initialize=_C_init, within=pe.NonNegativeReals, bounds=(
        0, 1000), doc='Concentrations, units of g/kg')  # Variable

    m.F_out = pe.Var(m.t, initialize=0, within=pe.NonNegativeReals, bounds=(
        0, 3), doc='Outflow [kg/s]')  # Flow out of reactor to storage

    m.M = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                 bounds=(0, m.Mmax), doc='Fermenter hold-up in kg')
    m.R = pe.Var(m.t, m.j, initialize=1, within=pe.Reals,
                 bounds=(-100, 100), doc='units of g/ (kg s)')
    m.q = pe.Var(m.t, m.j, initialize=1, within=pe.Reals, bounds=(-100, 100),
                 doc='fermentation reactions kinetic expresions [g/kg s]')
    # Storage Variable
    m.S = pe.Var(m.t, m.j, initialize=0, within=pe.NonNegativeReals, bounds=(
        0, m.Mmax), doc='Product storage mass for each component [kg]')

    # Differential Variables
    m.dCdt = dae.DerivativeVar(
        m.C, wrt=m.t, bounds=(-10000, 10000), initialize=0)
    m.dMdt = dae.DerivativeVar(
        m.M, wrt=m.t, bounds=(-10000000, 10000000), initialize=0)
    m.dSdt = dae.DerivativeVar(
        m.S, wrt=m.t, bounds=(-1000000, 1000000), initialize=0)

    # ODEs
    def _Diff_mass(m, t):
        if t == m.t.first():  # Initial condition
            return m.M[t] == m.M0
        else:
            return m.dMdt[t] == m.final_time*(m.Fin[t] - m.F_out[t])
    m.Diff_mass = pe.Constraint(m.t, rule=_Diff_mass)

    def _Diff_comp(m, t, j):
        if t == m.t.first():  # Initial condition
            return m.C[t, j] == m.C0[j]
        else:
            return m.M[t]*m.dCdt[t, j] == m.final_time*(m.Fin[t]*(m.Cin[t, j]-m.C[t, j]) - m.F_out[t]*m.C[t, j] + m.M[t]*m.R[t, j])
    m.Diff_comp = pe.Constraint(m.t, m.j, rule=_Diff_comp)

    def _Diff_storage(m, t, j):
        if t == m.t.first():  # Initial condition
            return m.S[t, j] == 0
        else:
            return m.dSdt[t, j] == m.final_time*(m.F_out[t]*m.C[t, j]/1000)
    m.Diff_storage = pe.Constraint(m.t, m.j, rule=_Diff_storage)

    # Discretization Scheme
    discretizer_t = pe.TransformationFactory('dae.finite_difference')
    # Lagrange seems to be too complex to solve for the model
    discretizer_t.apply_to(m, nfe=num_elements, wrt=m.t, scheme='BACKWARD')

    # Some scheduling constraints, MINLP approach
    # Scheduling discrete decision variables
    m.AssignVar = pe.Var(m.t, m.phases, within=pe.Binary,
                         doc='Logical switch for each phase')

    def _Assign_constraint(m, t):
        return sum(m.AssignVar[t, p] for p in m.phases) == 1
    m.Assign_constraint = pe.Constraint(m.t, rule=_Assign_constraint)

    def _no_return_to_inoc(m, t):
        t_list = list(m.t)
        if t == m.t.first():
            return pe.Constraint.Skip
        t_idx = t_list.index(t)
        t_prev = t_list[t_idx - 1]
        return m.AssignVar[t, 'Inoc'] <= m.AssignVar[t_prev, 'Inoc']
    m.no_return_to_inoc = pe.Constraint(m.t, rule=_no_return_to_inoc)

    def _no_return_to_fb(m, t):
        t_list = list(m.t)
        if t == m.t.first():
            return pe.Constraint.Skip
        t_idx = t_list.index(t)
        t_prev = t_list[t_idx - 1]
        # FB can only be active if previous was Inoc or FB
        return m.AssignVar[t, 'FB'] <= m.AssignVar[t_prev, 'FB'] + m.AssignVar[t_prev, 'Inoc']
    m.no_return_to_fb = pe.Constraint(m.t, rule=_no_return_to_fb)

    def _no_return_to_out(m, t):
        t_list = list(m.t)
        if t == m.t.first():
            return pe.Constraint.Skip
        t_idx = t_list.index(t)
        t_prev = t_list[t_idx - 1]
        # Out can only be active if previous was FB or Out
        return m.AssignVar[t, 'Out'] <= m.AssignVar[t_prev, 'Out'] + m.AssignVar[t_prev, 'FB']
    m.no_return_to_out = pe.Constraint(m.t, rule=_no_return_to_out)

    def _min_phase_duration(m, p):
        min_duration_fraction = 0.05
        return sum(m.AssignVar[t, p] for t in m.t if t != m.t.first()) >= min_duration_fraction * num_elements
    m.min_phase_duration = pe.Constraint(m.phases, rule=_min_phase_duration)

    # -----------------------------------------------------------------------------------

    # Flow constraints
    def _Feed_constraint(m, t):
        inoc = m.F_liquified_fibers[t]
        fb = m.F_C5liquid[t] + m.F_liquified_fibers[t]
        return m.Fin[t] == inoc * m.AssignVar[t, 'Inoc'] + fb * m.AssignVar[t, 'FB']

        # return m.Fin[t] == inoc * m.binaria_no_binaria[t,'Inoc'] + fb * m.binaria_no_binaria[t,'FB'] + out * m.binaria_no_binaria[t,'Out']
        # if t*m.final_time <= 20*60*60:
        #     return m.Fin[t] == m.F_liquified_fibers[t]
        # else:
        #     return m.Fin[t] == m.F_C5liquid[t] + m.F_liquified_fibers[t]
        # return m.Fin[t]==m.F_C5liquid[t] + m.F_liquified_fibers[t]
    m.Feed_constraint = pe.Constraint(m.t, rule=_Feed_constraint)

    def _Feed_constraint2(m, t):
        return m.Fin[t] <= (2*(628+2487)*(1/60)*(1/60))*(1 - m.AssignVar[t, 'Out'])
    m.Feed_constraint2 = pe.Constraint(
        m.t, rule=_Feed_constraint2)  # To ensure proper Out switch

    def _Feed_concentration_constraint(m, t, j):
        inoc = m.C_liquified_fibers[j]
        fb = (m.F_C5liquid[t]*m.C_C5liquid[j]+m.F_liquified_fibers[t] *
              m.C_liquified_fibers[j])/(m.F_C5liquid[t] + m.F_liquified_fibers[t] + 1e-6)
        # return m.Cin[t,j] == inoc * m.binaria_no_binaria[t,'Inoc'] + fb * m.binaria_no_binaria[t,'FB'] + out * m.binaria_no_binaria[t,'Out']
        return m.Cin[t, j] == inoc * m.AssignVar[t, 'Inoc'] + fb * m.AssignVar[t, 'FB']

        # if t*m.final_time <= 20*60*60:
        #     return m.Cin[t,j] == m.C_liquified_fibers[j]
        # else:
        #     return m.Cin[t,j]*(m.F_C5liquid[t] + m.F_liquified_fibers[t]) == (m.F_C5liquid[t]*m.C_C5liquid[j]+m.F_liquified_fibers[t]*m.C_liquified_fibers[j])
        # return m.Cin[t,j]*(m.F_C5liquid[t] + m.F_liquified_fibers[t])==(m.F_C5liquid[t]*m.C_C5liquid[j]+m.F_liquified_fibers[t]*m.C_liquified_fibers[j])
    m.Feed_concentration_constraint = pe.Constraint(
        m.t, m.j, rule=_Feed_concentration_constraint)

    def _Feed_concentration_constraint2(m, t, j):
        return m.Cin[t, j] <= (m.F_C5liquid[t]*m.C_C5liquid[j]+m.F_liquified_fibers[t]*m.C_liquified_fibers[j])/(m.F_C5liquid[t] + m.F_liquified_fibers[t] + 1e-6) * (1 - m.AssignVar[t, 'Out'])
    m.Feed_concentration_constraint2 = pe.Constraint(
        m.t, m.j, rule=_Feed_concentration_constraint2)  # To ensure proper Out switch

    def _FeedOut_constraint(m, t):
        return m.F_out[t] <= m.AssignVar[t, 'Out'] * 2
    m.FeedOut_constraint = pe.Constraint(m.t, rule=_FeedOut_constraint)

    # -------------------------------------------------------------

    # pH modeling
    m.pH = pe.Var(initialize=5.39, bounds=(5.36, 5.4),
                  within=pe.NonNegativeReals, doc='pH')
    m.eta_T = pe.Param(
        initialize=0.3, doc='Temperature efficiency factor. Value between 0 and 1')
    m.eta_severity = pe.Param(initialize=1, doc='Severity factor')

    def _eta_pH_init(m, t):
        return pe.exp(-((pe.value(m.pH)-5.178044612)**2)/(2*((1.088854751)**2)))
    m.eta_pH = pe.Var(m.t, within=pe.NonNegativeReals, initialize=_eta_pH_init, bounds=(
        0, 1.1), doc='pH efficiency factor. Value between 0 and 1')

    def _eq_eta_pH(m, t):
        return m.eta_pH[t] == pe.exp(-((m.pH-5.178044612)**2)/(2*((1.088854751)**2)))
    m.eq_eta_pH = pe.Constraint(m.t, rule=_eq_eta_pH)

    def _eta_init(m, t):
        return m.eta_severity*m.eta_T*pe.value(m.eta_pH[t])
    m.eta = pe.Var(m.t, initialize=_eta_init, bounds=(0, 1.1),
                   doc='temperature and pH dependence of reaction rates')

    def _eq_eta(m, t):
        return m.eta[t] == m.eta_severity*m.eta_T*m.eta_pH[t]
    m.eq_eta = pe.Constraint(m.t, rule=_eq_eta)

    # Hydrolisis and fermentation
    m.Ce = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        # bounds=(0, 10000))
        0, 1000), doc='Enzyme types concentrations, units of g/kg')
    m.Cef = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        # bounds=(0, 10000))
        0, 1000), doc='Free enzyme types concentrations, units of g/kg')
    m.Ceb = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        # bounds=(0, 10000))
        0, 1000), doc='Bounded enzyme types concentrations, units of g/kg')
    m.CebC = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        0, 1000), doc='Concentration of adsorbed enzymes to cellulose g/kg')
    m.CebX = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        0, 1000), doc='Concentration of adsorbed enzymes to xylan g/kg')

    m.r1 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals, bounds=(
        0, 100), doc='Cellulose to cellobiose rate, g/kg s')
    m.r2 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Cellulose to glucose rate, g/kg s')
    m.r3 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Cellobiose to glucose rate, g/kg s')
    m.r4 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Xylan to xylose rate, g/kg s')
    m.r5 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Xylan to acetic acid rate, g/kg s')

    m.Y_CO2_G = pe.Param(
        initialize=0.47, doc='CO2 production from glucose uptake [kg/kg]')
    m.Y_CO2_X = pe.Param(
        initialize=0.4, doc='CO2 production from xylose uptake [kg/kg]')
    m.KI_F_S = pe.Param(
        initialize=0.05, doc='Furfural uptake self inhibition constant [g/kg]')
    m.KI_F_G = pe.Param(
        initialize=0.75, doc='Glucose inhibition on furfural uptake [g/kg]')
    m.KI_HMF_F = pe.Param(
        initialize=0.25, doc='Furfural inhibition on 5-HMF uptake [g/kg]')
    m.KI_F_X = pe.Param(
        initialize=0.35, doc='Xylose inhibition on furfural uptake [g/kg]')
    m.qmax_F = pe.Param(initialize=4.6706E-5,
                        doc='Maximum furfural uptake [1/s]')
    m.KIP_G = pe.Param(
        initialize=4890, doc='Glucose uptake self inhibition parameter [g/kg]')
    m.KSP_G = pe.Param(
        initialize=1.342, doc='Glucose uptake self inhibition parameter [g/kg]')
    m.PMP_G = pe.Param(
        initialize=103, doc='Ethanol inhibition in glucose uptake [g/kg]')
    m.gamma_G = pe.Param(
        initialize=1.42, doc='Ethanol inhibition in glucose uptake [-]')
    m.Y_Eth_G = pe.Param(
        initialize=0.47, doc='Ethanol production from glucoe uptake [kg/kg]')
    m.Y_Cell_G = pe.Param(
        initialize=0.115, doc='Biomass growth on glucose [kg/kg]')
    m.m_G = pe.Param(initialize=2.6944E-5,
                     doc='Maintenance coefficient for biomass growth on glucose [1/s]')
    m.qmax_G = pe.Param(initialize=0.000318,
                        doc='Maximum glucose uptake rate [1/s]')
    m.KIP_X = pe.Param(
        initialize=81.3, doc='Xylose uptake self inhibition parameter [g/kg]')
    m.KSP_X = pe.Param(
        initialize=3.4, doc='Xylose uptake self inhibition parameter [g/kg]')
    m.PMP_X = pe.Param(
        initialize=100.2, doc='Ethanol inhibition on xylose uptake [g/kg]')
    m.gamma_X = pe.Param(
        initialize=0.608, doc='Ethanol inhibition on xylose uptake[-]')
    m.Y_Eth_X = pe.Param(
        initialize=0.4, doc='Ethanol production from xylose uptake [kg/kg]')
    m.Y_Cell_X = pe.Param(
        initialize=0.162, doc='Biomass growth on xylose [kg/kg]')
    m.m_X = pe.Param(initialize=1.8611E-5,
                     doc='Maintenance coefficient for biomass growth on xylose [1/s]')
    m.qmax_X = pe.Param(initialize=0.00083444,
                        doc='Maximum xylose uptake rate [1/s]')
    # KACS in manuscript
    m.KIP_ACT = pe.Param(
        initialize=2.5, doc='Acetate uptake self inhibition [g/kg]')
    m.KI_ACT_G = pe.Param(
        initialize=2.74, doc='Acetate inhibition on glucose uptake [g/kg]')
    m.KI_ACT_X = pe.Param(
        initialize=0.2, doc='Acetate inhibition on xylose uptake [g/kg]')
    m.Y_ACT_HMF = pe.Param(
        initialize=0.23392, doc='Acetate production from 5HMF uptake [kg/kg]')
    m.Y_CO2_HMF = pe.Param(
        # YCO2S in table
        initialize=0.1, doc='CO2 production from 5HMF uptake [kg/kg]')
    m.qmax_ATC = pe.Param(initialize=1.2292E-5,
                          doc='Maximum acetate uptake rate [1/s]')
    m.KIP_HMF = pe.Param(
        # KHMF_S in table
        initialize=0.5, doc='5HMF uptake self inhibition [g/kg]')
    m.KI_HMF_G = pe.Param(
        initialize=2, doc='5HMF inhibition on glucose uptake [g/kg]')
    m.KI_HMF_X = pe.Param(
        initialize=10, doc='5HMF inhibition on xylose uptake [g/kg]')
    m.qmax_HMF = pe.Param(initialize=8.7576E-5,
                          doc='Maximum 5HMF uptake rate [1/s]')

    m.K0G = pe.Param(
        initialize=1, doc='Parameter for pH dependency in glucose rate of fermentation model')
    m.K1G = pe.Param(initialize=5.388758642823563,
                     doc='Parameter for pH dependency in glucose rate of fermentation model')
    m.K2G = pe.Param(initialize=0.009698396119741,
                     doc='Parameter for pH dependency in glucose rate of fermentation model')
    m.K0X = pe.Param(
        initialize=1, doc='Parameter for pH dependency in xylose rate of fermentation model')
    m.K1X = pe.Param(initialize=5.375237819425663,
                     doc='Parameter for pH dependency in xylose rate of fermentation model')
    m.K2X = pe.Param(initialize=0.009314982725521,
                     doc='Parameter for pH dependency in xylose rate of fermentation model')

    m.alpha_enzymes = pe.Param(m.e, initialize={
                               '1': 0.5, '2': 0.3, '3': 0.2}, doc='Fraction of each enzyme type (between 0 and 1)')
    m.max_ads_enz = pe.Param(m.e, initialize={
                             '1': 0.015, '2': 0.01, '3': 0.01}, doc='Maximum adsorbed enzymes [-]')
    m.k_ads = pe.Param(
        m.e, initialize={'1': 0.84, '2': 0.1, '3': 0.1}, doc='Adsorption constant [-]')

    # Enzyme balances and kinetics
    def _enzyme_fractions(m, t, e):
        return m.Ce[t, e] == m.alpha_enzymes[e]*m.C[t, 'E']
    m.enzyme_fractions = pe.Constraint(m.t, m.e, rule=_enzyme_fractions)

    def _bounded_free_equilibrium(m, t, e):
        return m.Ce[t, e] == m.Ceb[t, e] + m.Cef[t, e]
    m.bounded_free_equilibrium = pe.Constraint(
        m.t, m.e, rule=_bounded_free_equilibrium)

    def _adsorbed_free_equilibrium(m, t, e):
        return (m.Ceb[t, e])*(1+m.k_ads[e]*m.Cef[t, e]) == (m.C[t, 'CS'] + m.C[t, 'XS']+m.C[t, 'LS'])*m.max_ads_enz[e]*((m.k_ads[e]*m.Cef[t, e])/1)
    m.adsorbed_free_equilibrium = pe.Constraint(
        m.t, m.e, rule=_adsorbed_free_equilibrium)

    def _bounded_enzyme_concentration(m, t, e):
        if e == '1' or e == '2':
            return m.CebC[t, e]*(m.C[t, 'CS'] + m.C[t, 'XS']+m.C[t, 'LS']) == m.Ceb[t, e]*((m.C[t, 'CS'])/1)
        else:
            return m.CebX[t, e]*(m.C[t, 'CS'] + m.C[t, 'XS']+m.C[t, 'LS']) == m.Ceb[t, e]*((m.C[t, 'XS'])/1)
    m.bounded_enzyme_concentration = pe.Constraint(
        m.t, m.e, rule=_bounded_enzyme_concentration)

    # Reaction rates
    def _r1_definition(m, t):
        K1_r1 = 0.00034
        IC1_r1 = 0.0014
        IX1_r1 = 0.1007
        IG1_r1 = 0.073
        IF1_r1 = 10
        IEth1_r1 = 0.15
        return m.r1[t] == (K1_r1*m.eta[t]*m.CebC[t, '1']*m.C[t, 'CS'])/(1+(m.C[t, 'C']/IC1_r1)+(m.C[t, 'X']/IX1_r1)+(m.C[t, 'G']/IG1_r1)+(m.C[t, 'F']/IF1_r1)+(m.C[t, 'Eth']/IEth1_r1))
    m.r1_definition = pe.Constraint(m.t, rule=_r1_definition)

    def _r2_definition(m, t):
        K2_r2 = 0.0023
        IC2_r2 = 132
        IX2_r2 = 0.029
        IG2_r2 = 0.34
        IF2_r2 = 10
        return m.r2[t] == (K2_r2*m.eta[t]*(m.CebC[t, '1']+m.CebC[t, '2'])*m.C[t, 'CS'])/(1+(m.C[t, 'C']/IC2_r2)+(m.C[t, 'X']/IX2_r2)+(m.C[t, 'G']/IG2_r2)+(m.C[t, 'F']/IF2_r2))
    m.r2_definition = pe.Constraint(m.t, rule=_r2_definition)

    def _r3_definition(m, t):
        K3_r3 = 0.07
        I3_r3 = 24.3
        IX3_r3 = 201
        IG3_r3 = 3.9
        IF3_r3 = 10
        return m.r3[t] == (K3_r3*m.eta[t] * m.Cef[t, '2']*m.C[t, 'C'])/(I3_r3*(1+(m.C[t, 'X']/IX3_r3)+(m.C[t, 'G']/IG3_r3)+(m.C[t, 'F']/IF3_r3))+m.C[t, 'C'])
    m.r3_definition = pe.Constraint(m.t, rule=_r3_definition)

    def _r4_definition(m, t):
        K4_r4 = 0.0087
        IC4_r4 = 24.3
        IX4_r4 = 201
        IG4_r4 = 2.34
        IF4_r4 = 10
        return m.r4[t] == (K4_r4*m.eta[t]*m.CebX[t, '3']*m.C[t, 'XS'])/(1+(m.C[t, 'C']/IC4_r4)+(m.C[t, 'X']/IX4_r4)+(m.C[t, 'G']/IG4_r4)+(m.C[t, 'F']/IF4_r4))
    m.r4_definition = pe.Constraint(m.t, rule=_r4_definition)

    def _r5_definition(m, t):
        Beta_r5 = 0.5
        return m.r5[t] == Beta_r5*m.r4[t]
    m.r5_definition = pe.Constraint(m.t, rule=_r5_definition)

    # Kinetics
    def _q_definition(m, t, j):
        if j == 'G':
            return m.q[t, j] == (1/m.Y_Eth_G)*((m.qmax_G*(m.K0G*pe.exp(-(((m.pH-m.K1G)**2)/(2*(m.K2G**2))))))*m.C[t, 'Cell']*(m.C[t, 'G']/(m.KSP_G+m.C[t, 'G']+(((m.C[t, 'G'])**2)/(m.KIP_G)))))*(1-(m.C[t, 'Eth']/m.PMP_G)**m.gamma_G)*((m.KI_F_G)/(m.KI_F_G+m.C[t, 'F']))*((m.KI_ACT_G)/(m.KI_ACT_G+m.C[t, 'ACT']))*((m.KI_HMF_G)/(m.KI_HMF_G+m.C[t, 'HMF']))
        elif j == 'X':
            return m.q[t, j] == (1/m.Y_Eth_X)*((m.qmax_X*(m.K0X*pe.exp(-(((m.pH-m.K1X)**2)/(2*(m.K2X**2))))))*m.C[t, 'Cell']*((m.C[t, 'X'])/(m.KSP_X+m.C[t, 'X']+((m.C[t, 'X']**2)/(m.KIP_X)))))*(1-((m.C[t, 'Eth'])/(m.PMP_X))**m.gamma_X)*((m.KI_F_X/(m.KI_F_X+m.C[t, 'F'])))*((m.KI_ACT_X/(m.KI_ACT_X+m.C[t, 'ACT'])))*((m.KI_HMF_X/(m.KI_HMF_X+m.C[t, 'HMF'])))
        elif j == 'F':
            return m.q[t, j] == m.qmax_F*m.C[t, 'Cell']*((m.C[t, 'F'])/(m.KI_F_S+m.C[t, 'F']))
        elif j == 'HMF':
            return m.q[t, j] == (m.qmax_HMF*m.C[t, 'Cell']*(m.C[t, 'HMF']/(m.C[t, 'HMF']+m.KIP_HMF))) * (m.KI_HMF_F/(m.KI_HMF_F+m.C[t, 'F']))
        elif j == 'ACT':
            return m.q[t, j] == m.qmax_ATC*m.C[t, 'Cell']*(m.C[t, 'ACT']/(m.C[t, 'ACT']+m.KIP_ACT))
        elif j == 'Cell':
            return m.q[t, j]*(m.C[t, 'G']+m.C[t, 'X']) == (m.C[t, 'G']/(1))*((m.q[t, 'G']-m.m_G*m.C[t, 'Cell'])*m.Y_Cell_G)+(m.C[t, 'X']/(1))*((m.q[t, 'X']-m.m_X*m.C[t, 'Cell'])*m.Y_Cell_X)
        else:
            return pe.Constraint.Skip
    m.q_definition = pe.Constraint(m.t, m.j, rule=_q_definition)

    # Reaction balances
    def _R_definition(m, t, j):
        if j == 'CS':
            return m.R[t, j] == -m.r1[t]-m.r2[t]
        elif j == 'XS':
            return m.R[t, j] == -m.r4[t]-m.r5[t]
        elif j == 'LS':
            return m.R[t, j] == 0
        elif j == 'C':
            return m.R[t, j] == m.r1[t]-m.r3[t]
        elif j == 'G':
            return m.R[t, j] == m.r2[t]+m.r3[t]-m.q[t, 'G']
        elif j == 'X':
            return m.R[t, j] == m.r4[t]-m.q[t, 'X']
        elif j == 'F':
            return m.R[t, j] == 0 - m.q[t, 'F']
        elif j == 'E':
            return m.R[t, j] == 0
        elif j == 'AC':
            return m.R[t, j] == m.r5[t]
        elif j == 'Eth':
            return m.R[t, j] == m.q[t, 'G']*m.Y_Eth_G+m.q[t, 'X']*m.Y_Eth_X
        elif j == 'HMF':
            return m.R[t, j] == -m.q[t, 'HMF']
        elif j == 'ACT':
            return m.R[t, j] == m.q[t, 'HMF']*m.Y_ACT_HMF - m.q[t, 'ACT']
        elif j == 'CO2':
            return m.R[t, j] == m.q[t, 'G']*m.Y_CO2_G + m.q[t, 'X']*m.Y_CO2_X + m.q[t, 'ACT']*m.Y_CO2_HMF
        elif j == 'Cell':
            return m.R[t, j] == m.q[t, 'Cell']
        else:
            return m.R[t, j] == 0
    m.R_definition = pe.Constraint(m.t, m.j, rule=_R_definition)

    def _obj(m):
        # sum = 0
        # if t >= m.tiempoFB / m.final_time:

        #     sum += m.S[t, 'Eth']
        # return -1 * (50*m.M0_yeast-(5/1000)*m.C[m.t.last(),'Eth']*m.M[m.t.last()])
        # return m.S[m.t.last(),'Eth']

        # Trying to sum the last 10% of the time horizon to avoid weird binaries rn
        t_list = list(m.t)
        n_last = max(1, int(0.1 * len(t_list)))
        return sum(m.S[t, 'Eth'] for t in t_list[-n_last:])

        # return m.C[m.t.last(),'Eth']*m.M[m.t.last()]
    m.obj = pe.Objective(rule=_obj, sense=pe.maximize)

    # extra stuff
    m.F_C5liquid[m.t.first()].fix(0)
    # m.F_liquified_fibers[m.t.first()].fix(0)

    return m


# Ignore the simulation model currently. not used at all at the moment.
def SimulationModel(total_time=200*60*60,
                    num_elements=1,
                    M0_prev=0,
                    C0_prev={'CS': 0, 'XS': 0, 'LS': 0, 'C': 0, 'G': 0, 'X': 0, 'F': 0, 'E': 0,
                             'AC': 0, 'Cell': 0, 'Eth': 0, 'CO2': 0, 'ACT': 0, 'HMF': 0, 'Base': 0},
                    pH_val=5.318,
                    M_yeast=100,
                    F_LFibers=2487*(1/60)*(1/60),
                    F_C5=628*(1/60)*(1/60),
                    ):

    # Creacion del modelo
    m = pe.ConcreteModel(name='fermentation_model')
    # VersionSimulacion, tiempo total como parametro
    m.final_time = pe.Param(initialize=(total_time))

    # Conjuntos
    m.t = dae.ContinuousSet(bounds=(0, 1))
    m.j = pe.Set(initialize=['CS', 'XS', 'LS', 'C', 'G', 'X', 'F',
                 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base'])
    m.e = pe.Set(initialize=['1', '2', '3'])

    # Inputs
    m.M0_prev = pe.Param(initialize=M0_prev)
    m.C0_prev = pe.Param(m.j, initialize=C0_prev)
    m.F_C5liquid = pe.Param(initialize=F_C5, doc='C5liquid flow [kg/s]')
    m.F_liquified_fibers = pe.Param(
        initialize=F_LFibers, doc='Liquified fibers flow [kg/s]')
    m.C_C5liquid = pe.Param(m.j, initialize={'CS': 1.2, 'XS': 0.5, 'LS': 0.7, 'C': 0, 'G': 10, 'X': 29.7, 'F': 0.5, 'E': 0,
                            'AC': 4.1, 'Cell': 0, 'Eth': 0, 'CO2': 0, 'ACT': 0.1, 'HMF': 0.3, 'Base': 0}, doc='C5liquid concentration [g/kg]')
    m.C_liquified_fibers = pe.Param(m.j, initialize={'CS': 50, 'XS': 1, 'LS': 78, 'C': 0, 'G': 98, 'X': 59, 'F': 0.2, 'E': 4.9,
                                    'AC': 16, 'Cell': 0, 'Eth': 0, 'CO2': 0, 'ACT': 0.1, 'HMF': 0.1, 'Base': 8.6}, doc='Liquified fibers concentration [g/kg]')

    # Condiciones iniciales y bounds
    m.M0_fibers = pe.Param(
        initialize=1e-8, doc='Initial liquified fibers hold up in the reactor [kg]')
    m.M0_yeast = pe.Param(initialize=M_yeast,
                          doc='Initial yeast hold up in the reactor [kg]')
    m.M0_water = pe.Param(
        initialize=2400, doc='Initial water hold up in the reactor [kg]')
    m.M0 = pe.Param(initialize=m.M0_fibers+m.M0_water+m.M0_yeast,
                    doc='Initial hold up in the reactor [kg]')
    m.Mmax = pe.Param(initialize=220000,
                      doc='Maximum hold up in the reactor [kg]')

    # El valor de C0 es tan bajito que inicializo el parametro y la variable en el mismo valor para asegurar consistencia
    def _C0(m, j):  # Inicializacion para el parametro
        if j == 'Cell':
            return (1000*m.M0_yeast)/(m.M0)
        else:
            return (m.C_liquified_fibers[j]*m.M0_fibers)/(m.M0)
    m.C0 = pe.Param(m.j, initialize=_C0,
                    # Parametro
                    doc='Initial concentration of the components involved [g/kg]')

    # Vriables
    m.Fin = pe.Var(m.t, initialize=0, within=pe.NonNegativeReals,
                   bounds=(0, 10), doc='Feed flow [kg/s]')
    m.Cin = pe.Var(m.t, m.j, initialize=0, within=pe.NonNegativeReals,
                   bounds=(0, 1000), doc='Feed composition [g/kg]')
    m.F_out = pe.Var(m.t, initialize=0, within=pe.NonNegativeReals,
                     bounds=(0, 2.66), doc='Outflow [kg/s]')

    def _C_init(m, t, j):  # Inicializacion para la variable
        return m.C0[j]

    m.C = pe.Var(m.t, m.j, initialize=_C_init, within=pe.NonNegativeReals, bounds=(
        0, 1000), doc='Concentrations, units of g/kg')  # Variable
    m.M = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                 bounds=(0, m.Mmax), doc='Fermenter hold-up in kg')
    m.R = pe.Var(m.t, m.j, initialize=1, within=pe.Reals,
                 bounds=(-100, 100), doc='units of g/ (kg s)')
    m.q = pe.Var(m.t, m.j, initialize=1, within=pe.Reals, bounds=(-100, 100),
                 doc='fermentation reactions kinetic expresions [g/kg s]')
    # Variable Storage
    m.S = pe.Var(m.t, m.j, initialize=0, within=pe.NonNegativeReals, bounds=(
        0, 1e6), doc='Product storage mass for each component [kg]')

    # Variables diferenciales
    m.dCdt = dae.DerivativeVar(
        m.C, wrt=m.t, bounds=(-10000, 10000), initialize=0)
    m.dMdt = dae.DerivativeVar(
        m.M, wrt=m.t, bounds=(-10000000, 10000000), initialize=0)
    m.dSdt = dae.DerivativeVar(
        m.S, wrt=m.t, bounds=(-1000000, 1000000), initialize=0)

    # Ecuaciones diferenciales
    def _Diff_mass(m, t):
        if t == m.t.first():  # Initial condition
            return m.M[t] == m.M0
        else:
            return m.dMdt[t] == m.final_time*(m.Fin[t] - m.F_out[t])
        -m.vx*m.dCdx[t, x, j] + m.R[t, x, j]
    m.Diff_mass = pe.Constraint(m.t, rule=_Diff_mass)

    def _Diff_comp(m, t, j):
        if t == m.t.first():  # Initial condition
            return m.C[t, j] == m.C0[j]
        else:
            return m.M[t]*m.dCdt[t, j] == m.final_time*(m.Fin[t]*(m.Cin[t, j]-m.C[t, j]) - m.F_out[t]*m.C[t, j] + m.M[t]*m.R[t, j])
    m.Diff_comp = pe.Constraint(m.t, m.j, rule=_Diff_comp)

    def _Diff_storage(m, t, j):
        if t == m.t.first():  # Initial condition
            return m.S[t, j] == 0
        else:
            # Inventario en kgs también
            return m.dSdt[t, j] == m.final_time*(m.F_out[t]*m.C[t, j]/1000)
    m.Diff_storage = pe.Constraint(m.t, m.j, rule=_Diff_storage)

    # Discretizacion !!!!
    discretizer_t = pe.TransformationFactory('dae.finite_difference')
    discretizer_t.apply_to(m, nfe=num_elements, wrt=m.t, scheme='BACKWARD')

    # Restricciones de flujo
    def _Feed_constraint(m, t):
        # if t*m.final_time <= 10*60*60:
        #     return m.Fin[t] == m.F_liquified_fibers
        # else:
        #     return m.Fin[t]==m.F_C5liquid[t] + m.F_liquified_fibers[t]
        return m.Fin[t] == m.F_C5liquid[t] + m.F_liquified_fibers[t]
    m.Feed_constraint = pe.Constraint(m.t, rule=_Feed_constraint)

    def _Feed_concentration_constraint(m, t, j):
        # if t*m.final_time <= 10*60*60:
        #     return m.Cin[t,j]==m.C_liquified_fibers[j]
        # else:
        #     return m.Cin[t,j]*(m.F_C5liquid[t] + m.F_liquified_fibers[t])==(m.F_C5liquid[t]*m.C_C5liquid[j]+m.F_liquified_fibers[t]*m.C_liquified_fibers[j])
        return m.Cin[t, j]*(m.F_C5liquid[t] + m.F_liquified_fibers[t]) == (m.F_C5liquid[t]*m.C_C5liquid[j]+m.F_liquified_fibers[t]*m.C_liquified_fibers[j])
    m.Feed_concentration_constraint = pe.Constraint(
        m.t, m.j, rule=_Feed_concentration_constraint)

    # pH modeling
    m.pH = pe.Param(initialize=pH_val)
    m.eta_T = pe.Param(
        initialize=0.3, doc='Temperature efficiency factor. Value between 0 and 1')
    m.eta_severity = pe.Param(initialize=1, doc='Severity factor')

    def _eta_pH_init(m, t):
        return pe.exp(-((pe.value(m.pH)-5.178044612)**2)/(2*((1.088854751)**2)))
    m.eta_pH = pe.Var(m.t, within=pe.NonNegativeReals, initialize=_eta_pH_init, bounds=(
        0, 1.1), doc='pH efficiency factor. Value between 0 and 1')

    def _eq_eta_pH(m, t):
        return m.eta_pH[t] == pe.exp(-((m.pH-5.178044612)**2)/(2*((1.088854751)**2)))
    m.eq_eta_pH = pe.Constraint(m.t, rule=_eq_eta_pH)

    def _eta_init(m, t):
        return m.eta_severity*m.eta_T*pe.value(m.eta_pH[t])
    m.eta = pe.Var(m.t, initialize=_eta_init, bounds=(0, 1.1),
                   doc='temperature and pH dependence of reaction rates')

    def _eq_eta(m, t):
        return m.eta[t] == m.eta_severity*m.eta_T*m.eta_pH[t]
    m.eq_eta = pe.Constraint(m.t, rule=_eq_eta)

    # Modelo hidrolisis + fermentacion
    m.Ce = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        # bounds=(0, 10000))
        0, 1000), doc='Enzyme types concentrations, units of g/kg')
    m.Cef = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        # bounds=(0, 10000))
        0, 1000), doc='Free enzyme types concentrations, units of g/kg')
    m.Ceb = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        # bounds=(0, 10000))
        0, 1000), doc='Bounded enzyme types concentrations, units of g/kg')
    m.CebC = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        0, 1000), doc='Concentration of adsorbed enzymes to cellulose g/kg')
    m.CebX = pe.Var(m.t, m.e, initialize=1, within=pe.NonNegativeReals, bounds=(
        0, 1000), doc='Concentration of adsorbed enzymes to xylan g/kg')

    m.r1 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals, bounds=(
        0, 100), doc='Cellulose to cellobiose rate, g/kg s')
    m.r2 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Cellulose to glucose rate, g/kg s')
    m.r3 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Cellobiose to glucose rate, g/kg s')
    m.r4 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Xylan to xylose rate, g/kg s')
    m.r5 = pe.Var(m.t, initialize=1, within=pe.NonNegativeReals,
                  bounds=(0, 100), doc='Xylan to acetic acid rate, g/kg s')

    m.Y_CO2_G = pe.Param(
        initialize=0.47, doc='CO2 production from glucose uptake [kg/kg]')
    m.Y_CO2_X = pe.Param(
        initialize=0.4, doc='CO2 production from xylose uptake [kg/kg]')
    m.KI_F_S = pe.Param(
        initialize=0.05, doc='Furfural uptake self inhibition constant [g/kg]')
    m.KI_F_G = pe.Param(
        initialize=0.75, doc='Glucose inhibition on furfural uptake [g/kg]')
    m.KI_HMF_F = pe.Param(
        initialize=0.25, doc='Furfural inhibition on 5-HMF uptake [g/kg]')
    m.KI_F_X = pe.Param(
        initialize=0.35, doc='Xylose inhibition on furfural uptake [g/kg]')
    m.qmax_F = pe.Param(initialize=4.6706E-5,
                        doc='Maximum furfural uptake [1/s]')
    m.KIP_G = pe.Param(
        initialize=4890, doc='Glucose uptake self inhibition parameter [g/kg]')
    m.KSP_G = pe.Param(
        initialize=1.342, doc='Glucose uptake self inhibition parameter [g/kg]')
    m.PMP_G = pe.Param(
        initialize=103, doc='Ethanol inhibition in glucose uptake [g/kg]')
    m.gamma_G = pe.Param(
        initialize=1.42, doc='Ethanol inhibition in glucose uptake [-]')
    m.Y_Eth_G = pe.Param(
        initialize=0.47, doc='Ethanol production from glucoe uptake [kg/kg]')
    m.Y_Cell_G = pe.Param(
        initialize=0.115, doc='Biomass growth on glucose [kg/kg]')
    m.m_G = pe.Param(initialize=2.6944E-5,
                     doc='Maintenance coefficient for biomass growth on glucose [1/s]')
    m.qmax_G = pe.Param(initialize=0.000318,
                        doc='Maximum glucose uptake rate [1/s]')
    m.KIP_X = pe.Param(
        initialize=81.3, doc='Xylose uptake self inhibition parameter [g/kg]')
    m.KSP_X = pe.Param(
        initialize=3.4, doc='Xylose uptake self inhibition parameter [g/kg]')
    m.PMP_X = pe.Param(
        initialize=100.2, doc='Ethanol inhibition on xylose uptake [g/kg]')
    m.gamma_X = pe.Param(
        initialize=0.608, doc='Ethanol inhibition on xylose uptake[-]')
    m.Y_Eth_X = pe.Param(
        initialize=0.4, doc='Ethanol production from xylose uptake [kg/kg]')
    m.Y_Cell_X = pe.Param(
        initialize=0.162, doc='Biomass growth on xylose [kg/kg]')
    m.m_X = pe.Param(initialize=1.8611E-5,
                     doc='Maintenance coefficient for biomass growth on xylose [1/s]')
    m.qmax_X = pe.Param(initialize=0.00083444,
                        doc='Maximum xylose uptake rate [1/s]')
    # KACS in manuscript
    m.KIP_ACT = pe.Param(
        initialize=2.5, doc='Acetate uptake self inhibition [g/kg]')
    m.KI_ACT_G = pe.Param(
        initialize=2.74, doc='Acetate inhibition on glucose uptake [g/kg]')
    m.KI_ACT_X = pe.Param(
        initialize=0.2, doc='Acetate inhibition on xylose uptake [g/kg]')
    m.Y_ACT_HMF = pe.Param(
        initialize=0.23392, doc='Acetate production from 5HMF uptake [kg/kg]')
    m.Y_CO2_HMF = pe.Param(
        # YCO2S in table
        initialize=0.1, doc='CO2 production from 5HMF uptake [kg/kg]')
    m.qmax_ATC = pe.Param(initialize=1.2292E-5,
                          doc='Maximum acetate uptake rate [1/s]')
    m.KIP_HMF = pe.Param(
        # KHMF_S in table
        initialize=0.5, doc='5HMF uptake self inhibition [g/kg]')
    m.KI_HMF_G = pe.Param(
        initialize=2, doc='5HMF inhibition on glucose uptake [g/kg]')
    m.KI_HMF_X = pe.Param(
        initialize=10, doc='5HMF inhibition on xylose uptake [g/kg]')
    m.qmax_HMF = pe.Param(initialize=8.7576E-5,
                          doc='Maximum 5HMF uptake rate [1/s]')

    m.K0G = pe.Param(
        initialize=1, doc='Parameter for pH dependency in glucose rate of fermentation model')
    m.K1G = pe.Param(initialize=5.388758642823563,
                     doc='Parameter for pH dependency in glucose rate of fermentation model')
    m.K2G = pe.Param(initialize=0.009698396119741,
                     doc='Parameter for pH dependency in glucose rate of fermentation model')
    m.K0X = pe.Param(
        initialize=1, doc='Parameter for pH dependency in xylose rate of fermentation model')
    m.K1X = pe.Param(initialize=5.375237819425663,
                     doc='Parameter for pH dependency in xylose rate of fermentation model')
    m.K2X = pe.Param(initialize=0.009314982725521,
                     doc='Parameter for pH dependency in xylose rate of fermentation model')

    m.alpha_enzymes = pe.Param(m.e, initialize={
                               '1': 0.5, '2': 0.3, '3': 0.2}, doc='Fraction of each enzyme type (between 0 and 1)')
    m.max_ads_enz = pe.Param(m.e, initialize={
                             '1': 0.015, '2': 0.01, '3': 0.01}, doc='Maximum adsorbed enzymes [-]')
    m.k_ads = pe.Param(
        m.e, initialize={'1': 0.84, '2': 0.1, '3': 0.1}, doc='Adsorption constant [-]')

    # Balance de enzimas
    def _enzyme_fractions(m, t, e):
        return m.Ce[t, e] == m.alpha_enzymes[e]*m.C[t, 'E']
    m.enzyme_fractions = pe.Constraint(m.t, m.e, rule=_enzyme_fractions)

    def _bounded_free_equilibrium(m, t, e):
        return m.Ce[t, e] == m.Ceb[t, e] + m.Cef[t, e]
    m.bounded_free_equilibrium = pe.Constraint(
        m.t, m.e, rule=_bounded_free_equilibrium)

    def _adsorbed_free_equilibrium(m, t, e):
        return (m.Ceb[t, e])*(1+m.k_ads[e]*m.Cef[t, e]) == (m.C[t, 'CS'] + m.C[t, 'XS']+m.C[t, 'LS'])*m.max_ads_enz[e]*((m.k_ads[e]*m.Cef[t, e])/1)
    m.adsorbed_free_equilibrium = pe.Constraint(
        m.t, m.e, rule=_adsorbed_free_equilibrium)

    def _bounded_enzyme_concentration(m, t, e):
        if e == '1' or e == '2':
            return m.CebC[t, e]*(m.C[t, 'CS'] + m.C[t, 'XS']+m.C[t, 'LS']) == m.Ceb[t, e]*((m.C[t, 'CS'])/1)
        else:
            return m.CebX[t, e]*(m.C[t, 'CS'] + m.C[t, 'XS']+m.C[t, 'LS']) == m.Ceb[t, e]*((m.C[t, 'XS'])/1)
    m.bounded_enzyme_concentration = pe.Constraint(
        m.t, m.e, rule=_bounded_enzyme_concentration)

    # Velocidades de reaccion
    def _r1_definition(m, t):
        K1_r1 = 0.00034
        IC1_r1 = 0.0014
        IX1_r1 = 0.1007
        IG1_r1 = 0.073
        IF1_r1 = 10
        IEth1_r1 = 0.15
        return m.r1[t] == (K1_r1*m.eta[t]*m.CebC[t, '1']*m.C[t, 'CS'])/(1+(m.C[t, 'C']/IC1_r1)+(m.C[t, 'X']/IX1_r1)+(m.C[t, 'G']/IG1_r1)+(m.C[t, 'F']/IF1_r1)+(m.C[t, 'Eth']/IEth1_r1))
    m.r1_definition = pe.Constraint(m.t, rule=_r1_definition)

    def _r2_definition(m, t):
        K2_r2 = 0.0023
        IC2_r2 = 132
        IX2_r2 = 0.029
        IG2_r2 = 0.34
        IF2_r2 = 10
        return m.r2[t] == (K2_r2*m.eta[t]*(m.CebC[t, '1']+m.CebC[t, '2'])*m.C[t, 'CS'])/(1+(m.C[t, 'C']/IC2_r2)+(m.C[t, 'X']/IX2_r2)+(m.C[t, 'G']/IG2_r2)+(m.C[t, 'F']/IF2_r2))
    m.r2_definition = pe.Constraint(m.t, rule=_r2_definition)

    def _r3_definition(m, t):
        K3_r3 = 0.07
        I3_r3 = 24.3
        IX3_r3 = 201
        IG3_r3 = 3.9
        IF3_r3 = 10
        return m.r3[t] == (K3_r3*m.eta[t] * m.Cef[t, '2']*m.C[t, 'C'])/(I3_r3*(1+(m.C[t, 'X']/IX3_r3)+(m.C[t, 'G']/IG3_r3)+(m.C[t, 'F']/IF3_r3))+m.C[t, 'C'])
    m.r3_definition = pe.Constraint(m.t, rule=_r3_definition)

    def _r4_definition(m, t):
        K4_r4 = 0.0087
        IC4_r4 = 24.3
        IX4_r4 = 201
        IG4_r4 = 2.34
        IF4_r4 = 10
        return m.r4[t] == (K4_r4*m.eta[t]*m.CebX[t, '3']*m.C[t, 'XS'])/(1+(m.C[t, 'C']/IC4_r4)+(m.C[t, 'X']/IX4_r4)+(m.C[t, 'G']/IG4_r4)+(m.C[t, 'F']/IF4_r4))
    m.r4_definition = pe.Constraint(m.t, rule=_r4_definition)

    def _r5_definition(m, t):
        Beta_r5 = 0.5
        return m.r5[t] == Beta_r5*m.r4[t]
    m.r5_definition = pe.Constraint(m.t, rule=_r5_definition)

    # --------------Definition of fermentation kinetic expresions-------------------------
    def _q_definition(m, t, j):
        if j == 'G':
            return m.q[t, j] == (1/m.Y_Eth_G)*((m.qmax_G*(m.K0G*pe.exp(-(((m.pH-m.K1G)**2)/(2*(m.K2G**2))))))*m.C[t, 'Cell']*(m.C[t, 'G']/(m.KSP_G+m.C[t, 'G']+(((m.C[t, 'G'])**2)/(m.KIP_G)))))*(1-(m.C[t, 'Eth']/m.PMP_G)**m.gamma_G)*((m.KI_F_G)/(m.KI_F_G+m.C[t, 'F']))*((m.KI_ACT_G)/(m.KI_ACT_G+m.C[t, 'ACT']))*((m.KI_HMF_G)/(m.KI_HMF_G+m.C[t, 'HMF']))
        elif j == 'X':
            return m.q[t, j] == (1/m.Y_Eth_X)*((m.qmax_X*(m.K0X*pe.exp(-(((m.pH-m.K1X)**2)/(2*(m.K2X**2))))))*m.C[t, 'Cell']*((m.C[t, 'X'])/(m.KSP_X+m.C[t, 'X']+((m.C[t, 'X']**2)/(m.KIP_X)))))*(1-((m.C[t, 'Eth'])/(m.PMP_X))**m.gamma_X)*((m.KI_F_X/(m.KI_F_X+m.C[t, 'F'])))*((m.KI_ACT_X/(m.KI_ACT_X+m.C[t, 'ACT'])))*((m.KI_HMF_X/(m.KI_HMF_X+m.C[t, 'HMF'])))
        elif j == 'F':
            return m.q[t, j] == m.qmax_F*m.C[t, 'Cell']*((m.C[t, 'F'])/(m.KI_F_S+m.C[t, 'F']))
        elif j == 'HMF':
            return m.q[t, j] == (m.qmax_HMF*m.C[t, 'Cell']*(m.C[t, 'HMF']/(m.C[t, 'HMF']+m.KIP_HMF))) * (m.KI_HMF_F/(m.KI_HMF_F+m.C[t, 'F']))
        elif j == 'ACT':
            return m.q[t, j] == m.qmax_ATC*m.C[t, 'Cell']*(m.C[t, 'ACT']/(m.C[t, 'ACT']+m.KIP_ACT))
        elif j == 'Cell':
            return m.q[t, j]*(m.C[t, 'G']+m.C[t, 'X']) == (m.C[t, 'G']/(1))*((m.q[t, 'G']-m.m_G*m.C[t, 'Cell'])*m.Y_Cell_G)+(m.C[t, 'X']/(1))*((m.q[t, 'X']-m.m_X*m.C[t, 'Cell'])*m.Y_Cell_X)
        else:
            return pe.Constraint.Skip
    m.q_definition = pe.Constraint(m.t, m.j, rule=_q_definition)

    # ---------------------- Definition of reaction rates------------------------------------------------
    def _R_definition(m, t, j):
        if j == 'CS':
            return m.R[t, j] == -m.r1[t]-m.r2[t]
        elif j == 'XS':
            return m.R[t, j] == -m.r4[t]-m.r5[t]
        elif j == 'LS':
            return m.R[t, j] == 0
        elif j == 'C':
            return m.R[t, j] == m.r1[t]-m.r3[t]
        elif j == 'G':
            return m.R[t, j] == m.r2[t]+m.r3[t]-m.q[t, 'G']
        elif j == 'X':
            return m.R[t, j] == m.r4[t]-m.q[t, 'X']
        elif j == 'F':
            return m.R[t, j] == 0 - m.q[t, 'F']
        elif j == 'E':
            return m.R[t, j] == 0
        elif j == 'AC':
            return m.R[t, j] == m.r5[t]
        elif j == 'Eth':
            return m.R[t, j] == m.q[t, 'G']*m.Y_Eth_G+m.q[t, 'X']*m.Y_Eth_X
        elif j == 'HMF':
            return m.R[t, j] == -m.q[t, 'HMF']
        elif j == 'ACT':
            return m.R[t, j] == m.q[t, 'HMF']*m.Y_ACT_HMF - m.q[t, 'ACT']
        elif j == 'CO2':
            return m.R[t, j] == m.q[t, 'G']*m.Y_CO2_G + m.q[t, 'X']*m.Y_CO2_X + m.q[t, 'ACT']*m.Y_CO2_HMF
        elif j == 'Cell':
            return m.R[t, j] == m.q[t, 'Cell']
        else:
            return m.R[t, j] == 0
    m.R_definition = pe.Constraint(m.t, m.j, rule=_R_definition)

    # def _obj(m):
    #     return 1
    # m.obj = pe.Objective(rule=_obj)

    return m


if __name__ == '__main__':

    logging.getLogger('pyomo').setLevel(logging.ERROR)

    # Init Working: 200 hours, 50 elements, feasible init from solution_reactor, fix F_out and F_C5 100-200, generate BaseMINLP

    # Initialization of the model
    # base = OptimizationModel(total_time=200*60*60, num_elements=50)
    # base = initialize_model(base, from_feasible=True, feasible_model='solution_reactor')

    # nominal_flow_F=2487*(1/60)*(1/60)
    # nominal_flow_C5=628*(1/60)*(1/60)

    # for t in base.t:
    #     if t*base.final_time <= 10*60*60:
    #         base.F_liquified_fibers[base.t.first()].value = 0
    #         base.F_C5liquid[t].fix(0)
    #         base.F_out[t].fix(0)
    #     elif t*base.final_time > 10*60*60 and t*base.final_time <= 100*60*60:
    #         # base.F_liquified_fibers[t].fix(nominal_flow_F)
    #         base.F_C5liquid[t].fix(nominal_flow_C5)
    #         base.F_out[t].fix(0)
    #     else:
    #         base.F_liquified_fibers[t].fix(0)
    #         base.F_C5liquid[t].fix(0)

    # solver = SolverFactory('gams')
    # base.results = solver.solve(base, tee=True)
    # # base.results = solver.solve(base, solver='conopt', tee=True)
    # generate_initialization(m=base, model_name = 'BaseMINLP')

    # Currently I should only need opti (and not base), as I already have a working init
    solver2 = SolverFactory('gams')

    add_options = [
        'GAMS_MODEL.optfile = 1;',
        '$onecho > dicopt.opt',
        # 'maxcycles 20',
        # 'stop 3',
        'nlpsolver conopt',
        '$offecho',
        '$onecho > conopt.opt',
        'rvhess 0',
        'lmmxsf 1',
        'lsanr 25',
        'lfiter 10000',
        '$offecho',
        'option reslim=3600;',
        'option iterlim=150000;',
        'option domlim=10000;'
    ]

    # Init Working: 200 hours, 50 elements, feasible init from solution_reactor, fix F_out and F_C5 0-100-200, generate BaseMINLP
    # Solu Working: 250 hours, 50 elements, feasible init from BaseMINLP, fix F_out and F_C5 0-120-250, generate Working

    opti = OptimizationModel(total_time=200*60*60, num_elements=50)
    opti = initialize_model(opti, from_feasible=True,
                            feasible_model='BaseMINLP')

    # for t in opti.t:
    #     if t*opti.final_time <= 10*60*60:
    #         # opti.F_liquified_fibers[opti.t.first()].value = 0
    #         # opti.F_C5liquid[t].fix(0)
    #         opti.F_out[t].fix(0)
    #     # elif t*opti.final_time > 10*60*60 and t*opti.final_time <= 70*60*60:
    #     #     opti.F_C5liquid[t].fix(nominal_flow_C5)
    #     #     opti.F_out[t].fix(0)
    #     # elif t*opti.final_time > 70*60*60 and t*opti.final_time <= 100*60*60: # Try
    #     #     opti.F_out[t].fix(0)
    #     elif t*opti.final_time > 10*60*60 and t*opti.final_time <= 100*60*60: # Current
    #         opti.F_C5liquid[t].fix(nominal_flow_C5)
    #         opti.F_out[t].fix(0)
    #     else:
    #         opti.F_liquified_fibers[t].fix(0)
    #         opti.F_C5liquid[t].fix(0)

    # for t in opti.t:
    #     if t*opti.final_time <= 10*60*60:
    #         opti.F_liquified_fibers[opti.t.first()].value = 0
    #         opti.F_C5liquid[t].fix(0)
    #         opti.F_out[t].fix(0)
    #     elif t*opti.final_time > 10*60*60 and t*opti.final_time <= 100*60*60:
    #         # base.F_liquified_fibers[t].fix(nominal_flow_F)
    #         opti.F_C5liquid[t].fix(nominal_flow_C5)
    #         opti.F_out[t].fix(0)
    #     else:
    #         opti.F_liquified_fibers[t].fix(0)
    #         opti.F_C5liquid[t].fix(0)

    # , io_options={'reslim': 3600, 'iterlim': 1000000, 'domlim': 10000})
    opti.results = solver2.solve(
        opti, solver='dicopt', tee=True, add_options=add_options)
    # SolverFactory('gams').solve(opti, solver='baron', tee=True, add_options=['option optcr=0.001;', 'option optca=0.01;'])

    # opti.results = solver.solve(opti, solver='conopt', tee=True)
    # generate_initialization(m=opti, model_name = 'WorkingMINLPFixed')

    # opti results

    time_points2 = [t * pe.value(opti.final_time) / 3600 for t in opti.t]

    # Plot m.C for Ethanol, Xylose, Glucose, and Lignin over time
    components = ['CS', 'XS', 'LS', 'G', 'X',
                  'F', 'E', 'Cell', 'Eth', 'ACT', 'HMF']
    for j in components:
        concentrations = [pe.value(opti.C[t, j]) for t in opti.t]
        plt.plot(time_points2, concentrations, label=f'{j} Concentration')
    plt.xlabel('Time (hours)')
    plt.ylabel('Concentration (g/kg)')
    plt.title('Concentration of Components Over Time')
    plt.legend()
    plt.grid()
    plt.show()

    for p in phases:
        AssignVars = [pe.value(opti.AssignVar[t, p]) for t in opti.t]
        plt.plot(time_points2, AssignVars, label=f'{p} Binarias de cada fase')
    plt.xlabel('Time (hours)')
    plt.ylabel('Binarias (g/kg)')
    plt.legend()
    plt.grid()
    plt.show()

    # Plot m.M over time
    masses = [pe.value(opti.M[t]) for t in opti.t]
    Ethmasses = [(pe.value(opti.M[t])) *
                 (pe.value(opti.C[t, 'Eth']))/1000 for t in opti.t]
    # Calculate cumulative mass lost due to outflow
    plt.plot(time_points2, masses, label='Fermenter Hold-Up (m.M)')
    plt.plot(time_points2, Ethmasses, label='Ethanol capacity')
    plt.xlabel('Time (hours)')
    plt.ylabel('Mass (kg)')
    plt.title('Fermenter Hold-Up Over Time')
    plt.legend()
    plt.grid()
    plt.show()

    # Plot m.F_LF and m.F_C5 over time
    F_liquified_fibers = [pe.value(opti.F_liquified_fibers[t]) for t in opti.t]
    F_C5liquid = [pe.value(opti.F_C5liquid[t]) for t in opti.t]
    plt.plot(time_points2, F_liquified_fibers,
             label='Liquified Fibers Flow (m.F_LF)')
    plt.plot(time_points2, F_C5liquid, label='C5 Liquid Flow (m.F_C5)')
    plt.xlabel('Time (hours)')
    plt.ylabel('Flow (kg/s)')
    plt.title('Feed Flows Over Time')
    plt.legend()
    plt.grid()
    plt.show()

    # Plot F_out over time
    F_out_values = [pe.value(opti.F_out[t]) for t in opti.t]
    plt.plot(time_points2, F_out_values,
             label='Outflow Rate (F_out)', color='red', linewidth=2)
    plt.xlabel('Time (hours)')
    plt.ylabel('Flow (kg/s)')
    plt.title('Outflow Rate Over Time')
    plt.legend()
    plt.grid()
    plt.show()

    # Plot ethanol storage accumulation over time
    ethanol_storage = [pe.value(opti.S[t, 'Eth']) for t in opti.t]
    plt.plot(time_points2, ethanol_storage,
             label='Ethanol in Storage', color='green', linewidth=2)
    plt.xlabel('Time (hours)')
    plt.ylabel('Ethanol Mass in Storage (kg)')
    plt.title('Ethanol Storage Accumulation Over Time')
    plt.legend()
    plt.grid()
    plt.show()
