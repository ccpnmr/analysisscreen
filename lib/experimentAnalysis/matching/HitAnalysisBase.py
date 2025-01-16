#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2024"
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
__dateModified__ = "$dateModified: 2024-12-18 12:35:43 +0000 (Wed, December 18, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2020-05-15 09:30:25 +0000 (Fri, May 15, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================

import re
import pandas as pd
from tqdm import tqdm
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingDataFrames as mdf
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
import ccpn.AnalysisScreen.lib.experimentAnalysis.PeakAnalysis as pa
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisLib as hLib
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.Classifier as cl
from ccpn.ui.gui.lib.NoUIModuleBase import _DataModuleBase, SettingsChanged
from ccpn.core.lib.ContextManagers import notificationEchoBlocking

class HitsAnalysis(_DataModuleBase):
    '''
    The NoGui HitAnalysis module.
    Use this module to calculate/analyse Peak property changes/scores/matching classifications.
    This module is also called by the HitAnalysisGuiModule (one-way link). A registered notifier in the Gui will fire-back
    updated data upon any changes in the settings (e.g. calculationMode, calculationEngine...)
    '''
    sc = _DataModuleBase.settingsChanged
    calculationMode = sc.watchedProperty(SettingsChanged, mv.CalculationMode)
    calculationEngine = sc.watchedProperty(SettingsChanged, mv.CalculationEngine)
    displacementEngine = sc.watchedProperty(SettingsChanged, mv.DisplacementEngine)
    invertControlTarget = sc.watchedProperty(SettingsChanged, mv.UseControlAsFirstArg)
    scaleDeltaScore = sc.watchedProperty(SettingsChanged, mv.ScaleDeltaScore)
    totalScoreEngine = sc.watchedProperty(SettingsChanged, mv.TotalScoreEngine)
    totalMatchingScoreEngine = sc.watchedProperty(SettingsChanged, mv.TotalMatchingScoreEngine)
    relativeSNRatioEngine = sc.watchedProperty(SettingsChanged, mv.RelativeSNRatioEngine)

    def __init__(self, project, **kwds):
        super(HitsAnalysis, self).__init__(project=project, **kwds)
        #### Main dataframes
        self._data = mdf.PeakMatches1D()
        self._substancesData = mdf.SubstanceMatches1D()
        self._samplesData = mdf.SamplesMatches1D()
        ##### SpectrumGroups pointers (optional)
        self._referencesSGroup = None
        self._controlSGroup = None
        self._targetSGroup = None
        self._displacerSGroup = None
        self._spectrumGroups = []
        self._spectrumGroupsData = {}
        ##### Settings: private properties.
        self._calculationMode = mv.Height
        self._calculationEngine = pa.AbsoluteRelativeChange.MethodName # MethodName
        self._displacementEngine = pa.DisplacementFraction.MethodName  # MethodName
        self._invertControlTarget = False
        self._totalScoreEngine = mv.Sum
        self._totalMatchingScoreEngine = mv.Min
        self._relativeSNRatioEngine = mv.Mean
        self._scaleDeltaScore = False
        self._matchingScoreEngine = cl.RandomForest
        self._trainingMatchingClassifierExpType = mv.F
        self._trainingMatchingClassifierFilePath = None
        self._matchingConditionFilePath = hLib.getDefaultMatchingConditionFilePath()
        self._matchingConditionData = hLib._getMatchingConditionsData(experimentTypeName=self._trainingMatchingClassifierExpType)
        self._matchingIntraLimits = [0.005]
        ##### Matching classifier
        self._matchingClassifier = None
        self._setupMatchingClassifier(self._matchingScoreEngine)
        ##### Filters
        self._applyFilters = False
        self._activeFilters = [mv.Matches]
        self._matchesFilter = hLib.MatchesFilteringDefinition()
        self._substanceFilter = hLib.SubstancesFilteringDefinition()
        self._sampleFilter = hLib.SamplesFilteringDefinition()

    @property
    def data(self):
        return self._data

    @data.setter
    @hLib._setDataFrameType(mdf.PeakMatches1D)
    def data(self, df):
        self._data = df

    @property
    def substancesData(self):
        """:return: A ReferenceMatches1D dataframe. Automatically calculated from the self.data"""
        return self._substancesData

    @substancesData.getter
    def substancesData(self):
        # First apply filter to the main data if required by the settings
        df = self.data
        if self._applyFilters and mv.Matches in self._activeFilters:
            df = self.filterBy(self.data, self._matchesFilter.getConditions(), sortBy=self._matchesFilter.getSorting())
        substancesData = hLib.buildSubstancesDataFrame(df=df,
                                         referenceSubstancePids=df[mv.Reference_SubstancePid].dropna().unique(),
                                         referenceDeltaScoreCalcMode=self.totalScoreEngine,
                                         referenceMatchingScoreCalcMode=self.totalMatchingScoreEngine,
                                         referenceRelativeSNRCalcMode=self.relativeSNRatioEngine,
                                         scaleDeltaScores=self.scaleDeltaScore)
        # Second apply filter to the substance data
        if self._applyFilters and mv.Substance in self._activeFilters:
            substancesData = self.filterBy(substancesData, self._substanceFilter.getConditions(),
                                           sortBy=self._substanceFilter.getSorting())
        return substancesData

    @property
    def samplesData(self):
        """:return: A SamplesMatches1D dataframe. Automatically calculated from the self.data"""
        return self._samplesData

    @samplesData.getter
    def samplesData(self):

        df = self.data
        # First apply filter to the main data if required by the settings
        if (self._applyFilters and mv.Matches in self._activeFilters):
            df = self.filterBy(df, self._matchesFilter.getConditions(), sortBy=self._matchesFilter.getSorting())

        samplesData = hLib.buildSamplesDataFrame(df=df,
                                          targetSpectraPids=df[mv.Target_Pid].dropna().unique(),
                                          totScoreCalc=self.totalScoreEngine,
                                          referenceMatchingScoreCalcMode=self.totalMatchingScoreEngine,
                                          scaleDeltaScores=self.scaleDeltaScore,
                                          project=self.project)
        # Second apply filter to the sample data if required
        if (self._applyFilters and mv.Sample in self._activeFilters):
            samplesData = self.filterBy(samplesData, self._sampleFilter.getConditions(),
                                           sortBy=self._sampleFilter.getSorting())

        return samplesData

    @property
    def spectrumGroupsData(self):
        """:return: a dict containing the spectrumGroups Pids for each group (reference, control...)"""
        self._spectrumGroupsData = hLib._getSGDict(self._referencesSGroup, self._controlSGroup,
                                                        self._targetSGroup, self._displacerSGroup)
        return self._spectrumGroupsData

    @property
    def matchingClassifier(self):
        """
        :return: The MatchingClassifier instance. The classifier is a fitted classifier for scoring the
        matching confidence between a reference-peak and a target-peak. More Details in its base class.
        """
        return self._matchingClassifier

    @staticmethod
    def _convertFilterConditionToReadableFormat(conditionList):
        """
        Converts a list of conditions into a human-readable, JSON-safe, and XML-safe string.
        :param conditionList: List of lists where each sublist contains a condition and a value (e.g., [['>', '0.1'], ['<', '1']]).
        :return: A readable, safe string.
        """
        readable_conditions = []
        for condition, value in conditionList:
            # Map the operators to more human-readable terms
            readable_operator = mv.AllConditionsDict.get(condition, condition)  # Default to the original operator if unmapped
            readable_conditions.append(f"{readable_operator} {value}")
        return " and ".join(readable_conditions)


    @staticmethod
    def _camel2human(camel_str):
        """
        Converts camelCase or PascalCase to a human-readable string.
        Example: 'DisplacementFraction' -> 'Displacement Fraction'
        """
        return re.sub(r'(?<!^)(?=[A-Z])', ' ', camel_str)

    def getReportSettingsDict(self):
        """Creates a dictionary of settings with variable names as keys and their current values used exclusively to generate a human-readable report."""
        settings = {
            'Calculation Mode'            : self._camel2human(self._calculationMode).title(),
            'Calculation Engine'          : self._camel2human(self._calculationEngine).title(),
            'Displacement Engine'      : self._camel2human(self._displacementEngine).title(),
            'Total Score Engine'          : self._camel2human(self._totalScoreEngine).title(),
            'Relative S/N Engine'        :    self._camel2human(self._relativeSNRatioEngine).title(),
            'Scale Delta Score'           : 'Yes' if self._scaleDeltaScore else 'No',
            }
        # add the filtering options only if active and selected. Otherwise, it could be confusing
        if self._applyFilters and self._activeFilters:
            filters = {mv.Matches: self._matchesFilter.getConditions(),
                       mv.Substance: self._substanceFilter.getConditions(),
                       mv.Sample: self._sampleFilter.getConditions()
                       }
            for activeFilterName in self._activeFilters:
                conditionsDict = filters.get(activeFilterName, {})
                readableDict = {}
                for key, conditionList in conditionsDict.items():
                    readableDict[key] = self._convertFilterConditionToReadableFormat(conditionList)
                settings.update(readableDict)
        return settings

    def updateSignalChangeScores(self):
        self.data = hLib.reCalculateScoresByMode(self.data,
                                                 mode=self.calculationMode,
                                                 funcName=self.calculationEngine,
                                                 calculation = mv.CalculationEngine
                                                 )

    def updateDisplacementScores(self):
        self.data = hLib.reCalculateScoresByMode(self.data,
                                                 mode=self.calculationMode,
                                                 funcName=self.displacementEngine,
                                                 calculation = mv.DisplacementEngine
                                                 )

    def updateDeltaShifts(self):
        """ update the deltaShifts on self.data for reference-target and target-control positions"""
        self.data = hLib.recalculateDeltaShiftScores(self.data)

    def calculateSpectralSimilarities(self, limits=None):
        df = self.samplesData
        mainData = self.data
        targetPids = df[mv.Target_Pid]
        controlPids = df[mv.Control_Pid]
        with notificationEchoBlocking():
            for controlPid, targetPid in tqdm(zip(controlPids, targetPids)):
                controlSpectrum = self.project.getByPid(controlPid)
                targetSpectrum = self.project.getByPid(targetPid)
                sim = hLib.calculate1DspectralSimilarity(targetSpectrum, controlSpectrum, limits)
               # write on DF
                ixs = mainData[mainData[mv.Target_Pid] == targetPid].index
                mainData.loc[ixs, mv.Spectral_Similarity] = sim
        self.data = mainData
        return mainData

    def filterBy(self, dataFrame, conditions: dict, sortBy: dict, maxRow:int=None):
        """
        filter a dataframe based on multiple "&" conditions.
        :param dataFrame: Pandas DataFrame, E.g.: SubstanceData, SampleData
        :param conditions: dict; Dictionary with following syntax: {str:((str, value),...)}
                    keys: column name (must be present in the dataFrame columns)
                    values: tuple of tuple. Each inner tuple contains two items:
                        first: the condition operator as a str (one of ">", ">=", "<", "<=", "==")
                        second: the value for the condition; float, int or str.
                    E.g.:
                        {
                        headerName1: ((">",0.1),),
                        headerName2: (("==", "aString"),),
                        headerName3: ((">",0.5), ("<=",1)), ## this creates the between range.
                        }
        :param sortBy:  dict; keys: column name (must be present in the dataFrame columns)
                    value: bool,  True or False for Ascending sorting or not
        :param maxRow:  int; The maximum number to display, starting from the top. None to show all
        :return: the filtered dataFrame where all the given conditions are met.
        """
        return hLib._filterDataTable(dataFrame, conditions, sortBy, maxRow)

    @sc.registerNotifier
    def update(self, *args, **kwargs):
        """
        This method is automatically called upon a change in the settings.
        """
        pass

    def _setSpectrumGroups(self, sgDict):
        if isinstance(sgDict, dict):
            self._referencesSGroup = hLib._getSpectrumGroupFromDict(self.project, sgDict, mv.Reference_SgPid)
            self._controlSGroup = hLib._getSpectrumGroupFromDict(self.project, sgDict, mv.Control_SgPid)
            self._targetSGroup = hLib._getSpectrumGroupFromDict(self.project, sgDict, mv.Target_SgPid)
            self._displacerSGroup = hLib._getSpectrumGroupFromDict(self.project, sgDict, mv.Displacer_SgPid)
            self._spectrumGroups = [self._referencesSGroup,self._controlSGroup,self._targetSGroup,self._displacerSGroup]

    def _setupMatchingClassifier(self, classifierName, trainingPath=None, expType=mv.F, **kwargs):
        """
        :param classifierName: One of ClassifiersNames.keys e.g.: RandomForest, DecisionTree
        :param kwargs: kwargs for the Classifier object. More info and options in the main class
        :return: The trained classifier based on the _trainingMatchingClassifierFilePath
        """
        theClassifier = cl.ClassifiersNames.get(classifierName)
        dd = cl.DefaultClassifiersInputs.get(theClassifier)
        dd.update(kwargs)
        self._matchingClassifier = cl.MatchingClassifier(theClassifier, **dd)
        self._setTrainingClassifierFilePath(trainingPath, expType)
        df = cl.MatchingClassifier.readTrainingDataset(self._trainingMatchingClassifierFilePath)
        self._matchingClassifier.setTrainingData(df, fit=True)
        return self._matchingClassifier

    def _setTrainingClassifierFilePath(self, trainingPath=None, expType=mv.F):
        """
        :param trainingPath: The .xlsx file containing the training set
        :param expType: If the trainingPath is not given, define which
        :return:
        """
        if trainingPath is None and self._trainingMatchingClassifierFilePath is not None:
            trainingPath = self._trainingMatchingClassifierFilePath
        else:
            if expType in mv.MatchTrainingSet4Exp:
                self._trainingMatchingClassifierExpType = expType
                trainingPath = hLib.getDefaultTrainingMatchingClassifierFilePath(self._trainingMatchingClassifierExpType)
        if trainingPath is not None:
            self._trainingMatchingClassifierFilePath = trainingPath

    def _recalculateMatchingScoresData(self):
        from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.ConfidenceScoreDataBuilder import _calculateMatchingScoresFromConditionData
        data = _calculateMatchingScoresFromConditionData(self.project,
                                                         self.data,
                                                         self._matchingConditionData,
                                                         intraLimits=self._matchingIntraLimits,
                                                         rawDataDict=None,
                                                         rowIds=None)
        self.data = data
        return data

    def scoreMatchingPeaks(self, referencePeak, targetPeak, *args):
        """
        :param referencePeak: any 1D peak obj
        :param targetPeak: any 1D peak obj
        :param args:
               referenceOverlapsTolerance: float, consider two peaks overlapped if below this threshold (ppm)
               targetOverlapsTolerance: float consider a match dubious if a target peak has a
                                        neighbour peak within this threshold (ppm)
        :return: (label_ID, confidence)
                label_ID: int 0-5 as the matching label index (0 = Unlikely, 5 = VeryHigh).
                confidence: float 0-1, confidence of the assigned label
        """
        return hLib._getConfidenceScoreForPeaks(self.matchingClassifier, referencePeak, targetPeak, *args)

    def addNewMatches(self, peaks):
        """
        :param peaks: a list of peaks to be added as new match(es) in the main dataFrame (self.data).
        :return: the amended dataFrame

        Peaks must belong to the defined spectrumGroups spectra.
        If multiple peaks and each peak belong to a different spectrumGroup, it will appear as one new row, e.g.:
            ==> 1-Reference; 1-Control; 1-Target; 1-Displacer:
                ===============================================
                # | Reference | Control  | Target | Displacer
                1 |   r1      |  c1      | t1     | d1
                ===============================================

        If multiple peaks derived from one spectrumGroup, peaks will be added cyclically from the largest list.
        it will appear as two rows in the DF, e.g.:
            ==> 2-Reference(r1,r2); 1-Control; 1-Target; 1-Displacer:
                ===============================================
                # | Reference | Control  | Target | Displacer
                1 |   r1      |  c1      | t1     | d1
                2 |   r2      |  c1      | t1     | d1
                ===============================================

        If multiple peaks for each spectrumGroups, peaks are first sorted by ppm position
        then dispatched [Not recommended unless in even number and well distributed peaks], e.g.:
            ==> 2-Reference(r1,r2); 2-Control(c1,c2); 2-Target(t1,t2); 2-Displacer(d1,d2):
                ================================================
                # | Reference   | Control  | Target  | Displacer
                1 |  r1(7.0)    |  c1(7.1) | t1(7.1) | d1(7.1)
                2 |  r2(8.1)    |  c2(8.0) | t2(8.0) | d2(8.0)

        For complex operation and unevenly distributed peaks, use PeakMatching Algorithms instead.
        """
        self.data = hLib._addNewPeaksToDF(self.data, peaks, self._spectrumGroups)
        return self.data

    def addInitialPlaceHolders(self):
        """
        Setup dataFrame so that each row has a Reference-Control-Target-Displacer pointer from the SpectrumGroups.
        This will allow the GUI module table to display all spectra in the correct order facilitating
        the manual/semi-automatic analysis
        """
        df = hLib._addPlaceHolders(self.data, *self._spectrumGroups)
        self.data = df
        return self.data

    def removeSubstancesData(self, pids):
        """
        Remove all rows associated to a list of  Substance Pids.
        Here are used Pids instead of names (like for sample),
        because Substance pids are made by the name plus labelling, so using the name alone can give a wrong result.
        """
        df = hLib._removeRowsByValues(self.data, pids, mv.Reference_SubstancePid)
        self.data = df
        return self.data

    def removeSamplesData(self, names):
        """
        Remove all rows associated to a list of Sample Names
        """
        df = hLib._removeRowsByValues(self.data, names, mv.Sample_Name)
        self.data = df
        return self.data


if __name__ == '__main__':
    ### Testing with Mock data ####

    # or @HitsAnalysis.settingsChanged.register
    def _testCallback(*args, **kwargs):
        print('Value changed:', args)

    pd.set_option("display.max_rows", 10, "display.max_columns", 20)
    data = hLib._getMockPeakMatches1D()

    md = HitsAnalysis(project=None)
    md.settingsChanged.registerNotifier(_testCallback)
    md.data = data
    md.updateDeltaShifts()
    md.calculationMode = mv.Height
    md.updateSignalChangeScores()
    rd = md.substancesData
    sd = md.samplesData
    print(rd)
