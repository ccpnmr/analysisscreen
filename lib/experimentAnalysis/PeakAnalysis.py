#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2025"
__credits__ = ("Ed Brooksbank, Morgan Hayward, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Daniel Thompson",
               "Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Luca Mureddu $"
__dateModified__ = "$dateModified: 2025-03-11 19:28:27 +0000 (Tue, March 11, 2025) $"
__version__ = "$Revision: 3.3.1 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2020-05-15 09:30:25 +0000 (Fri, May 15, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================

from collections import OrderedDict as od
import numpy as np
from scipy.stats import ttest_ind
import abc
from ccpn.util.Logging import getLogger

class _SignalChange(abc.ABC):
    """
    Used in Screening for calculating/scoring differences between peak signal properties (height, volume, lw).
    The only method this class should have is "calculate".
    It can be called in a vectorised manner for example from Pandas DataFrames,
    therefore each argument can be an array and the return value is an array as well.
    This will boost the execution speed and there is no need of a ZeroDivision error catching.
    Subclass it for custom calculations. Include the @staticmethod decorator so that it can be called outside its class.
    """
    Info = '' # Brief description of the used equation
    Description = '' # e.g. a simplified representation of the used equation.
    MethodName = '' # method name

    @abc.abstractmethod
    def calculate(self, *args):
        """
        :param args: values to be compared
        :return: the calculated value as same type of inputs (float, ints or np.array) or None
        """
        pass


class SimpleRatio(_SignalChange):
    Description = 'V1/V2'
    MethodName = 'SimpleRatio'
    Info = 'V1 : +Target. Ligand signal in the presence of the target. \n' \
           'V2 : -Target. Ligand signal in the absence  of the target (Control). \n' \
           'A lower value indicates a greater value change. E.g. a larger Intensity drop. ' \
           'A value of 1 indicates no changes between +target and -Target signals. ' \
           'Values above 1 might suggest scaling issues.'

    @staticmethod
    def calculate(v1, v2, *args):

        return v1/v2


class AbsoluteRelativeChange(_SignalChange):
    """
    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Relative_change_and_difference

    """
    Description = '|V2|-|V1|/|V2|'
    MethodName = 'AbsoluteRelativeChange'
    Info = 'V1 : +Target. Ligand signal in the presence of the target. \n' \
           'V2 : -Target. Ligand signal in the absence  of the target (Control). \n' \
           'A higher value indicates a greater value change. E.g. a larger Intensity drop.'

    @staticmethod
    def calculate(v1, v2, *args):
        return (abs(v2)-abs(v1))/abs(v2)

class RelativeChange(_SignalChange):
    """
    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Relative_change_and_difference

    """
    Description = '(V2-V1)/V2'
    MethodName = 'RelativeChange'
    Info = 'V1 : +Target. Ligand signal in the presence of the target. \n' \
           'V2 : -Target. Ligand signal in the absence  of the target (Control). \n' \
           'A higher value indicates a greater value change. E.g. a larger Intensity drop.'

    @staticmethod
    def calculate(v1, v2, *args):
        return (v2-v1)/v2

class AbsoluteRelativeDifference(_SignalChange):
    """
    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Relative_change_and_difference

    """
    Description = '|V2-V1|/(|V1+V2|/2)'
    MethodName = 'AbsoluteRelativeDifference'
    Info = 'V1 : +Target. Ligand signal in the presence of the target. \n' \
           'V2 : -Target. Ligand signal in the absence  of the target (Control). \n' \
           'A higher value indicates a greater value change. E.g. a larger Intensity drop. ' \
           'A value of zero indicates no changes.'


    @staticmethod
    def calculate(v1, v2, *args):
        n = abs(v2 - v1)
        d = (abs(v1 + v2)) / 2
        return n / d

class STDEfficiency(_SignalChange):
    """
    References
    ----------
    .. [1]  Characterization of Ligand Binding by Saturation Transfer Difference NMR Spectroscopy.
            Mayer and Meyer, Angew Chem Int Ed Engl. 1999 Jun 14;38(12):1784-1788.
            doi: 10.1002/(SICI)1521-3773(19990614)38:12<1784::AID-ANIE1784>3.0.CO;2-Q. PMID: 29711196.
    """
    Description = '|off−on|/|off|'
    MethodName = 'STDefficiency'
    Info = 'V1 -> Off : Ligand signal from the Off resonance spectrum. \n' \
           'V2 -> On  : Ligand signal from the On  resonance spectrum. \n' \
           'A lower value indicates a lower efficiency.'

    @staticmethod
    def calculate(v1, v2, *args):
        return (abs(v1 - v2)) / abs(v1)

class WLOGSYFactor(_SignalChange):
    """
    References
    ----------
    .. [1]  Source: 1D NMR WaterLOGSY as an efficient method for fragment-based lead discovery
            Raingeval et al.,  (2019) Journal of Enzyme Inhibition and Medicinal Chemistry,
            34:1, 1218-1225, DOI: 10.1080/14756366.2019.1636235
    """
    MethodName = 'WLOGSYFactor'
    Description = '|V1 – V2|/|V2|'
    Info = 'V1 : +Target. Ligand signal in the presence of the target. \n' \
           'V2 : -Target. Ligand signal in the absence  of the target (Control). \n' \
           'A lower factor might indicate a solvent-exposed atom, a higher factor might indicate a buried atom.'

    @staticmethod
    def calculate(v1, v2, *args):
        return (abs(v1 - v2)) / abs(v2)


class DisplacementFraction(_SignalChange):
    """
    References
    ----------
    .. [1] TODO

    """
    Description = '[(V3/V2)-(V1/V2)]/1-(V1/V2)'
    MethodName = 'DisplacementFraction'
    Info = 'V1 : +Target. Ligand signal in the presence of the target. \n' \
           'V2 : -Target. Ligand signal in the absence  of the target (Control). \n' \
           'V3 : +Target+Displacer. Ligand signal in the presence of the target and displacer. \n' \
           'A greater value indicates a greater displacement of the ligand. A value equal to 0 might indicate' \
           'a non-competitive binding.'

    @staticmethod
    def calculate(v1, v2, v3, *args):
        return ((v3/v2)-(v1/v2)) / (1-(v1/v2))

class QBind(_SignalChange):
    """
    References
    ----------
    .. [1]  Source: 19F NMR-Based Fragment Screening for 14 Different Biologically
            Active RNAs and 10 DNA and Protein Counter-Screens. (2020) ChemBioChem, Oliver Binas et al.
            doi.org/10.1002/cbic.202000476

    """
    Description = '(V4/V3)/(V2/V1)'
    MethodName = 'QBind'
    Info = 'V1 : -Target (time 0) . Ligand signal in the absence  of the target (Control) at time 0. \n' \
           'V2 : -Target (time X) . Ligand signal in the absence  of the target (Control) at time X. \n' \
           'V3 : +Target (time 0) . Ligand signal in the presence of the target at time 0. \n' \
           'V4 : +Target (time X) . Ligand signal in the presence of the target at time x. \n' \
           ' The Qbind of the intensity ratios classifies in: \n' \
           ' - No binding hits: Qbind > 0.67; \n' \
           ' - Weak binding hits: Qbind between 0.66–0.33 \n' \
           ' - Strong binding hits: Qbind < 0.32:  '

    @staticmethod
    def calculate(v1, v2, v3, v4, *args):
        return (v4/v3)/(v2/v1)


class Ttest(_SignalChange):

    """
    NB not fully tested for screening

    References
    ----------
    .. [1] https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html
    .. [2] https://en.wikipedia.org/wiki/T-test#Independent_two-sample_t-test
    """
    MethodName = 'Ttest'
    Description = ''
    Info = "2-sided T-test for the null-hypothesis that 2 independent samples have identical (average) values."

    @staticmethod
    def calculate(v1, v2, *args):
        getLogger().warn('%s Not fully tested yet. ' %Ttest.MethodName)
        tt, f = ttest_ind(v1, v2, equal_var=False,)
        return f


#####################################################################################################################
#####################################    Engines in Lists and Dicts       ###########################################
#####################################################################################################################

# add to this list to include in the global usage (e.g. Screening UI)
CalculationEngineList = [
                        SimpleRatio,
                        RelativeChange,
                        AbsoluteRelativeChange,
                        AbsoluteRelativeDifference,
                        STDEfficiency,
                        WLOGSYFactor,
                        ]

DisplacementEngineList = [
                         DisplacementFraction
                         ]

EngineNamesDict = od([e.MethodName, e] for e in CalculationEngineList)
DisplacementEngineNamesDict = od([e.MethodName, e] for e in DisplacementEngineList)
