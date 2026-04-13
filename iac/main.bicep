param productName string = 'res'
param productShortName string = 'res'
param environment string

param costCenter string = ''
param department string = ''
param departmentEmail string = ''
param businessOwner string = ''

@description('Location for all resources.')
param location string = resourceGroup().location

param workspaceId string
param applicationVersion string = 'latest'

module roles '../ci-cd-templates/bicep/definitions/roles.bicep' = {
  name: 'roles'
}

module naming '../ci-cd-templates/bicep/definitions/naming.bicep' = {
  name: 'naming'
  params: {
    productName: productName
    productShortName: productShortName
    location: location
    environment: environment
    costCenter: costCenter
    department: department
    departmentEmail: departmentEmail
    businessOwner: businessOwner
  }
}

module vnet '../ci-cd-templates/bicep/resources/virtualNetwork.bicep' = {
  name: 'vnet'
  params: {
    vnetName: naming.outputs.virtualNetwork
    vnetAddressPrefix: '10.0.0.0/28'
    subnetConfigs: [
    {
    name: 'snet-${productName}-${environment}-eus'
    addressPrefix: '10.0.0.0/29'
    serviceEndpoints: [
      {
        service: 'Microsoft.Storage'
        locations: [
          location
        ]
      }
    ]
    delegation: {
      name: 'delegation'
      serviceName: 'Microsoft.App/environments'
    }
  }
  ]
    location: location
  }
}

module storageAccount '../ci-cd-templates/bicep/resources/storageAccount.bicep' = {
  name: 'storageAccount'
  params: {
    storageAccountName: naming.outputs.storage
    location: location
    tags: naming.outputs.tags
    accessPermission: 'Deny'
    acls: [
      {
        id: vnet.outputs.subnetId
        action: 'Allow'
      }
    ]
  }
}

module serverFarm '../ci-cd-templates/bicep/resources/serverFarmsFlexible.bicep' = {
  name: 'serverFarm'
  params: {
    serverFarmName: naming.outputs.appServicePlan
    location: location
  }
}

module functionApp '../ci-cd-templates/bicep/resources/consumptionSites.bicep' = {
  name: 'functionApp'
  params: {
    functionAppName: naming.outputs.function
    serverFarmId: serverFarm.outputs.id
    location: location
    storageAccountBlobUrl: storageAccount.outputs.blobEndpoint
    subnetId: vnet.outputs.subnetId
  }
}

module storageAccountBlobContributor '../ci-cd-templates/bicep/resources/roleAssignment.bicep' = {
  name: 'storageAccountBlobContributor'
  params: {
    roleDefinitionId: roles.outputs.storageBlobDataContributer
    principalId: functionApp.outputs.identityId
  }
}

module applicationInsights '../ci-cd-templates/bicep/resources/applicationInsights.bicep' = {
  name: 'applicationInsights'
  params: {
    applicationInsightsName: naming.outputs.appInsights
    location: location
    workspaceId: workspaceId
  }
}

module functionAppConfig '../ci-cd-templates/bicep/resources/sitesConfig.bicep' = {
  name: 'functionAppConfig'
  params: {
    sitesName: functionApp.outputs.name
    properties: {
      AzureWebJobsStorage: 'DefaultEndpointsProtocol=https;AccountName=${storageAccount.outputs.name};EndpointSuffix=${az.environment().suffixes.storage};AccountKey=${storageAccount.outputs.primaryKey}'
      FUNCTIONS_EXTENSION_VERSION: '~4'
      AzureWebJobsFeatureFlags: 'EnableWorkerIndexing'
      APPINSIGHTS_INSTRUMENTATIONKEY: applicationInsights.outputs.instrumentationKey
      APPLICATION_VERSION: applicationVersion
    }
  }
}

output functionAppId string = functionApp.outputs.id
output functionAppName string = functionApp.outputs.name
